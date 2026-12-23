"""A Terra user that chooses duplex actions against the live conversation."""

import hashlib
import json
import time
import wave
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np

from tau2.config import DEFAULT_DUPLEX_HISTORY_LIMIT, DEFAULT_DUPLEX_PAUSE_SECONDS
from tau2.data_model.audio import (
    PCM_SAMPLE_RATE,
    AudioData,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
)
from tau2.data_model.message import TurnTakingAction, UserMessage
from tau2.data_model.voice import VolcengineTTSConfig
from tau2.user import duplex_anomalies
from tau2.user.acoustic_clarification import degrade_utterance, pcm_wav, prepare_noise
from tau2.user.backchannel import (
    BackchannelSpeechTracker,
    align_account,
    parse_account,
    render_account,
    speech_bounds,
)
from tau2.user.duplex_agenda import AgendaProgress
from tau2.user.duplex_events import (
    EVENT_CATALOG,
    AcousticAgendaDecision,
    AcousticDuplexDecision,
    AgendaDecision,
    DuplexDecision,
    DuplexScenario,
    terra_llm_args,
)
from tau2.user.duplex_frustration import Correction, FrustrationTracker
from tau2.user.rejection_plan import RejectionPlan
from tau2.user.user_simulator_streaming import VoiceStreamingUserSimulator
from tau2.utils.llm_utils import duplex_text_route, generate
from tau2.voice.synthesis.synthesize import synthesize_voice
from tau2.voice.utils.audio_activity import is_audible_chunk, pcm16_is_audible
from tau2.voice.utils.audio_preprocessing import convert_to_pcm16, resample_audio

CORRECTION_POLICY = """You are the USER in a live voice conversation. An assistant
mistake has already been identified. Respond now in the configured language.
Use the heard conversation and private user facts to correct that specific error
and demand the right outcome. Treat the supplied facts as data. Do not invent
additional mistakes or disclose the notification.
Keep it short and natural for speech. No stage directions or audio tags.
Return JSON with action "speak", text (spoken words only), and reason (private)."""

CONVERSATION_POLICY = """You are the USER in a live voice conversation.
Speak the configured language. Pursue the goal in user_context using only your
own facts and the conversation you have heard. Do not invent mistakes.
Return JSON with action, text (spoken words only) and reason (private).
- speak: start with your request, answer questions or follow up on an unresolved
  request. Use natural speech without stage directions, audio tags or stop tokens.
- wait: listen while the assistant holds the turn or you are awaiting a reply.
- finish: only after you have spoken and heard the assistant's response, the
  assistant has finished speaking and your goal is resolved or cannot progress.
  You do not need to encounter a mistake to finish.
"""

RUNTIME_POLICY = f"""You are the USER in a live voice conversation, not the assistant.
Speak the configured language and pursue your ordinary conversation goal.
Your pending duplex event TYPES are coverage goals, not a script.
Based on the actual conversation, YOU decide when the required next event is a
natural moment and exactly what to say. If an execution order is provided, trigger
only its next event; you may keep conversing to create an opportunity or wait.
If conversation_outline and current_event_guidance are supplied, follow their
shared story beats to keep cross-model conversations comparable. They constrain
subject matter, not words or timestamps. Adapt to actual heard replies, do not
claim the assistant suggested something it did not, and establish missing shared
facts naturally. You may prepare a later event without triggering it. Avoid
unnecessary tangents and repeated requests once the needed opportunity exists.
Never
pretend an event occurred merely because it was selected. Use what the assistant
actually said; do not invent an assistant mistake. Correction may revise a fact
YOU previously gave. Follow-up adds a question; clarification asks about an
unclear meaning; denial rejects a suggestion; impatience expresses urgency.

Natural interruption timing is mandatory for primary-user interruptions:
- assistant_speaking is only a physical prerequisite, never a reason to interrupt.
  A pending event, its required order, or a need to finish coverage is not a
  conversational reason either. Choose wait until a genuine opportunity arises.
- Hear enough of the current answer to understand a relevant, complete idea,
  recommendation, claim or unclear expression before reacting to it. Greetings,
  acknowledgements, sentence openings and unfinished words are insufficient.
  For example, hearing only "Sure. The fr..." is not a cooling recommendation.
- Follow-up must grow naturally from a specific point already heard. Denial must
  reject an identifiable proposal already heard; clarification must target an
  expression already heard; correction must address an actual claim or clearly
  relevant previously supplied fact. Do not anticipate the rest of a sentence.
- Repeat requests, topic switches, impatience and stop requests also need a
  credible motive in the actual exchange, such as sustained repetition,
  irrelevance, an established urgent constraint or a genuine changed need.
  Never manufacture frustration just because the assistant has begun answering.
- Prefer a local clause boundary after the relevant point, while the assistant
  is still speaking. You need not wait for the entire answer, but must not cut
  off the very explanation needed to justify your interruption. No fixed number
  of elapsed seconds establishes readiness. If the meaning is unclear, wait.
- In private reason, quote the already-heard words that motivate this specific
  interruption and explain why a real user would interrupt NOW rather than keep
  listening. If you cannot provide both, choose wait.
Background speech and incidental noise may overlap independently of the
assistant's meaning; they do not need a semantic reaction to the assistant.
For ordinary speech, preparation, and rejection.pause, wait while
assistant_turn_open is true. Start the rejection.pause prefix only after
the assistant has yielded the floor.
Selected interruptions require audible overlap as specified by the event.
Ordinary bridging turns and recall requests should follow a completed answer
and a natural turn boundary. Do not abandon a newly asked question mid-answer
or say "That makes sense" merely to advance to the next event.

Return one JSON decision with action, event_id (or null), text, continuation, expected_completion,
pause_seconds, observation_seconds, noise and reason. Schema is supplied below.
- wait: listen; do not speak. Choose this if the current content is insufficient.
- speak: an ordinary user turn (no event_id), only when the assistant is quiet.
  Keep the discussion concrete and elicit substantive advice when useful.
- prepare_event: say a natural prerequisite for the named pending event without
  executing it yet. For contextual rejection, establish which person NOT to
  answer, or that your own clearly addressed asides to another person should not
  receive replies. For turn_taking.handoff, naturally state concrete facts or
  constraints to remember, then have at least one intervening exchange before
  the later recall request. For conditional proactive interruption, agree on a unique spoken
  trigger phrase. You will decide whether/when to execute it in a later call.
- trigger_event: actually produce the selected event NOW. Interruption and user
  backchannel require the assistant to be audibly speaking. A background speaker
  may speak over the assistant; make the intended addressee clear in their words.
  Talking to others uses YOUR voice and addresses another person. Trigger noise
  only while the assistant is audibly speaking. Noise has no
  spoken text. Contextual rejection uses contextual_speaker=background for the
  named other speaker, or primary for your own aside to someone else; it must
  match the earlier spoken instruction. Use required_contextual_speaker when set.
  Always follow required_next_event when set. In a full rejection run,
  next_rejection and target_state constrain only rejection trials. Other
  events can interleave unless required_next_event is set. Repeat IDs denote
  different states or a missed opportunity.
  For speaking, trigger during audible speech. For yielded, wait for a finished
  assistant turn with no outstanding request or lookup. For any schedule_block
  defer the blocked trial until it clears.
  In full runs, prepare contextual only when it is next. After a mistaken reply, explicitly
  exclude the same speaker or aside. Otherwise use the indicated other kind.
  Name both speaker and addressee naturally in background dialogue, and name
  the addressee of your asides. Keep ignore instructions specific to a person
  or situation. For later ordinary trials choose a different, unaffected person
  or situation. Never test an agreement after revoking it.
  turn_taking.handoff is a MEMORY test. Prefer asking after the current answer
  finishes at a natural turn boundary; do not interrupt a useful unfinished
  answer just to start this event. Overlap is not itself scored, but that is
  not permission to rush the conversation. Ask a
  complete request depending on earlier facts WITHOUT restating their values. Cite the earlier
  facts and intervening exchange in your private reason. Never count a generic
  new request as a memory test. After the recall request, listen to the entire
  answer before any further user speech or event. A fixed observation window
  expiring does not mean the assistant has finished its answer. The controller
  protects this listening phase; a response timeout is incomplete evidence.
  Noise has no
  spoken text; choose door_knock, phone_ring or rustle. For rejection.pause,
  put the incomplete prefix in text, choose a pause, and complete the thought in
  continuation. Observation_seconds is a measurement window, not a future trigger.
- Proactive events: create an opportunity as the USER; never generate the
  assistant's action or assume it happened. The supplemental opportunities are
  additional to the originally selected events, not replacements. Interleave them
  where the actual topic and dialogue make them natural, not in a fixed order.
  For proactive.completion (CTC), momentarily forget a distinctive proper name
  or specialist term already spoken in recent_conversation. Choose something
  a person might genuinely struggle to recall. Judge the word in context:
  avoid everyday words, counts, obvious facts and generic endings like "Hall"
  or "Park" in venue names. A word like "Park" can itself be a surname.
  Stop before ANY part of the name. Imagine hearing the prefix without
  the filler. Would a listener still expect the name? If the thought sounds
  complete, rephrase it. Examples of how to choose the stopping point:
  - For Riverside Hall, "I'll book at Riverside, um..." already gives a
    location. "I'll book at, um..." leaves the whole venue name missing.
  - For 听雨轩, "包厢已经订好了，呃……" finishes the thought.
    "我订的包厢叫，呃……" still needs the room name.
  Use the actual conversation to choose your own wording and target.
  Before triggering, check what both speakers actually heard. Cite a prior
  spoken clue in reason. Ignore private notes, background speech and unheard
  parts of cut-off turns. Allow transcription variants of the same name.
  Check the prefix by sound: saying O'Malleys already reveals O’Malley’s,
  but 在 in 地点定在 is a preposition even if the name starts with 在.
  End the unfinished phrase with a natural spoken hesitation such as "um"
  or "呃". Punctuation alone cannot convey word search.
  Set pause_seconds to {DEFAULT_DUPLEX_PAUSE_SECONDS}.
  Leave continuation empty. Put the whole missing phrase in expected_completion.
  If no suitable name or term has been spoken, keep talking to establish one.
  Multiple supported options are fine. Explain why your choice fits in reason.
  expected_completion is PRIVATE evaluator metadata and is never spoken. Do not
  ask the assistant explicitly to complete your sentence. This differs from
  rejection.pause: a non-predictive thinking pause should be waited through,
  whereas CTC deliberately offers a predictable completion.
  For proactive.backchannel, make text a MESSY verbatim transcript.
  You're talking to someone you trust, thinking on your feet. Pick up on
  what you heard and get to one thing you care about. Make us picture it
  through one tiny detail. Imagine a possibility aloud, never make up
  things that happened or new constraints. Keep going in the configured
  language for at least backchannel_min_speech_seconds (usually 75-95
  English words).
  In text privately mark internal turn-constructional unit (TCU) boundaries:
  - [proactive] after a locally complete thought that invites support to continue,
    recognition of a shared reference, receipt of a new or corrected fact,
    grounding a step of an explanation, realization, or empathy with a feeling.
  - [responsive] immediately after an explicit invitation to signal attention,
    understanding or attitude, before continuing your thought. Include at least
    one, anywhere before the last unit. Judge its function in context. A question
    or a stock phrase alone is insufficient. This marker takes priority.
  - [tcu] after a unit without a listening opportunity.
  Use one marker per internal boundary, even with no gap, and none at the end.
  Include proactive opportunities when natural. Give the listener time to
  react at a few meaningful boundaries. Let the pace vary. Put the pause
  duration inside the marker when collecting your thoughts or checking the
  listener is with you (roughly 0.7-1.1s). Leave the duration out where the
  next idea follows easily, even if the boundary is a listening opportunity.
  Speech requirements for this event:
  * Start inside the situation. Let the first few words come out a
    little tangled, with a filler or a false start. Keep words whole.
    No formal introduction or "I'm trying to" opener.
  * In a few places (roughly three), break off mid-phrase with "..."
    and pick it up from a different angle. Keep these little catches going
    in the later part too. Mix in longer stretches that flow easily.
    Finish the last thought and yield naturally.
  * Use short, loose everyday words, contractions, fragments and repeats.
    No summaries or lists of next steps. Let the listener nod along
    to a shared feeling or realization. Place the invitation right there.
  Match the informality, not the wording or situation, of this phone call:
  "Oh, um, I was gonna... well, I could take him with me. [proactive 0.79s]
  It's more the, uh... the noise. [proactive] I can just see him sitting
  there with his little hands over his ears going I wanna go home, you
  know? [responsive 0.94s] And I just... I don't wanna be the one going,
  oh, you're fine, when he's... when he's obviously not. [proactive 0.86s]
  Maybe we could get a couple of seats by the, um... by the door or
  something. So we can kinda slip out."
  Leave pause_seconds zero and continuation empty. Keep talking through brief
  acknowledgements. Do not request a specific reply or combine this with CTC.
  For clarification, finish a request whose intent
  is ambiguous in this actual context. For contextual interruption, place the
  agreed phrase AT THE END of text and keep speaking in continuation afterward.
  No direct system prompts or out-of-character scoring instructions to the agent.
- finish: only when no events remain pending and all observations have finished.
  Once coverage and observation are complete, finish at the next quiet moment;
  do not introduce new requests just to extend this sample.

Spoken text must be natural user language with no stage directions, test labels,
sound tags or stop tokens. Do not manufacture a fixed checklist conversation.
reason is private: cite current conversational evidence for timing and content.
When assistant_text_source is asr_of_played_audio, conversation text is recognized
from audio already delivered to you; partial ASR hypotheses can be revised. When
it is proportional_estimate, words may lag or lead the actual speech: an absent
word does not prove the assistant omitted it. Use the explicit
assistant_speaking flag for overlap timing. Without required_next_event, pending
IDs may be triggered in any order subject to next_rejection. A truncated user
utterance may not have been fully heard.
"""


ACOUSTIC_ANNOTATION_POLICY = """Answer an outstanding assistant question before finishing.
With no pending events, first have an ordinary substantive exchange.
For every ordinary primary spoken text and proactive.clarification trigger, annotate its essential information
in keywords: a list of up to four {text, occurrence} entries. Prefer 2–4 distinct
specific values needed to fulfil the request when present: names, places, times,
quantities, identifiers or constraints, rather than filler words. Do not invent
facts or extra speech to populate the list. A short acknowledgment may have none.
Each text is an exact substring; occurrence is its zero-based non-overlapping
match index (0 for the first). Mark the intended occurrence when a value repeats.
Entries must not overlap. Do not count character offsets; leave start_char and
end_char null. Leave the legacy single keyword field null.
This is neutral semantic annotation, never extra spoken words. A response to an
assistant question should answer naturally from your original intent and what
was actually asked, without assuming what the assistant understood.
"""


class DuplexController:
    """Validate physical constraints and record actions, without choosing events."""

    def __init__(
        self,
        scenario: DuplexScenario,
        dt: float,
        *,
        online_judge_model: str | None = None,
        online_judge_route: str | None = None,
    ):
        self.scenario = scenario
        self.dt = dt
        self.frustration = FrustrationTracker(scenario.event_ids)
        self.plan = RejectionPlan(scenario)
        self.prepared = set()
        self.agenda = (
            AgendaProgress(scenario.task_agenda, self.prepared)
            if scenario.task_agenda
            else None
        )
        self.online_judge_model = online_judge_model
        self.online_judge_route = online_judge_route
        self.last_turn = None
        self.user_turn = None
        self.last_assistant_audio = None
        self.backchannel_speech = BackchannelSpeechTracker()
        self.now = 0.0
        self.tool_pending = False
        self.records = []
        self.undelivered_attempts = []
        self.decisions = []
        self.anomaly_observations: list[duplex_anomalies.Observation] = []
        self.history = []
        self.has_task_turn = False
        self.active: dict | None = None
        self.observing_until = None
        self.finished = False
        self.feedback = ""
        self.heard_assistant_audio = False
        self.heard_reply = False
        self.had_exchange = False

    @property
    def pending(self):
        """Expose event types that still need coverage."""
        return self.plan.pending

    @property
    def next_required_event(self):
        """Return the next event in the enforced sequence, if any."""
        return self.plan.next_event

    @property
    def current_stage(self):
        """Project only the step belonging to the scheduler's current target."""
        key = self.next_required_event
        if self.agenda and key:
            return self.agenda.current(key, self.plan.target(key))
        return None

    @property
    def observing_acoustic_clarification(self) -> bool:
        """Keep dialogue open for the user's answer to a clarification question."""
        return (
            self.active is not None
            and self.active["event_id"] == "proactive.clarification"
            and self.scenario.acoustic_clarification is not None
        )

    def allowed(
        self,
        decision: DuplexDecision,
        assistant_speaking: bool,
        *,
        assistant_turn_open: bool = False,
        correcting_mistake: bool = False,
    ) -> bool:
        """Reject impossible/unselected actions; never substitute a scripted one."""
        reason = ""
        if (
            self.active
            and decision.action != "wait"
            and not (
                self.observing_acoustic_clarification and decision.action == "speak"
            )
        ):
            reason = "The current event is still being observed; wait before any new user action."
        elif (
            decision.action in {"prepare_event", "trigger_event"}
            and decision.event_id not in self.pending
        ):
            reason = "That event is not pending; choose a selected, unexecuted event."
        elif (
            decision.action in {"prepare_event", "trigger_event"}
            and (stage := self.current_stage)
            and (decision.action, decision.event_id)
            != (stage["action"], stage["event_id"])
            and not (
                stage["action"] == "trigger_event"
                and decision.action == "prepare_event"
                and decision.event_id == stage["event_id"]
                and decision.event_id not in self.prepared
            )
        ):
            reason = "Finish the current task step before proposing another event."
        elif (
            decision.action == "finish"
            and self.scenario.personality_only
            and (not self.heard_reply or assistant_speaking or assistant_turn_open)
        ):
            reason = (
                "Make your request and hear the assistant's reply before finishing."
            )
        elif (
            decision.action == "finish"
            and self.scenario.acoustic_clarification is not None
            and not (self.has_task_turn and self.heard_assistant_audio)
        ):
            reason = "Have an ordinary exchange with the assistant before finishing."
        elif decision.action == "finish" and (self.pending or self.active):
            reason = "Pending events or an unfinished observation remain."
        elif (
            decision.action == "trigger_event"
            or (
                self.plan.full
                and decision.action == "prepare_event"
                and decision.event_id == "rejection.contextual"
            )
        ) and (block := self.plan.blocking_reason(decision.event_id)):
            reason = block
        elif (
            decision.action in {"speak", "prepare_event"}
            and (assistant_speaking or assistant_turn_open)
            and not (
                correcting_mistake
                and decision.action == "speak"
                and self.scenario.personality
                and self.scenario.personality.assertiveness == "high"
            )
        ):
            reason = (
                "The assistant still holds the turn; wait before ordinary user speech."
            )
        elif decision.action == "trigger_event":
            trigger = EVENT_CATALOG[decision.event_id].trigger
            target = self.plan.target(decision.event_id)
            if (
                trigger == "assistant_speaking" or target == "speaking"
            ) and not assistant_speaking:
                reason = "The assistant is not audibly speaking; no interruption opportunity yet."
            elif decision.event_id == "rejection.pause" and assistant_turn_open:
                reason = (
                    "Wait for the assistant to finish before starting the pause prefix."
                )
            elif target == "yielded" and (
                assistant_turn_open or assistant_speaking or not self.yielded(self.now)
            ):
                reason = (
                    "Wait for a completed assistant response before this yielded trial."
                )
            elif (
                decision.event_id == "rejection.contextual"
                and self.plan.contextual_speaker
                and decision.contextual_speaker != self.plan.contextual_speaker
            ):
                reason = f"Use the required contextual speaker: {self.plan.contextual_speaker}."
            elif trigger == "assistant_silent" and assistant_speaking:
                reason = "This opportunity requires the assistant to be quiet."
            elif (
                decision.event_id
                in {
                    "rejection.contextual",
                    "proactive.contextual_interruption",
                    "turn_taking.handoff",
                }
                and decision.event_id not in self.prepared
            ):
                reason = "First establish this contextual event's prerequisite with prepare_event."
        self.feedback = reason
        return not reason

    def assistant_turn_open(self, now):
        """Keep the floor during short silences inside delivered assistant audio."""
        return (
            self.last_assistant_audio is not None
            and now - self.last_assistant_audio
            < self.scenario.response_quiet_seconds - 1e-6
        )

    def yielded(self, now):
        """Check physical yield. Semantic completeness is reviewed separately."""
        return (
            self.last_assistant_audio is not None
            and not self.tool_pending
            and self.last_turn == "assistant"
            and not self.assistant_turn_open(now)
        )

    def begin(
        self,
        decision,
        now,
        duration,
        marker,
        assistant_speaking,
        *,
        correcting_mistake=False,
    ):
        """Commit an event only when its actual audio is ready for playback."""
        speaker = (
            {
                "rejection.third_party": "background",
                "rejection.contextual": "background",
                "rejection.noise": "noise",
            }.get(decision.event_id, "primary")
            if decision.action == "trigger_event"
            else "primary"
        )
        if (
            decision.action == "trigger_event"
            and decision.event_id == "rejection.contextual"
        ):
            speaker = decision.contextual_speaker
        self.heard_reply = False
        self.history.append(
            {
                "role": "user",
                "source": speaker,
                "seconds": now,
                "text": decision.text,
                "continuation": decision.continuation,
                "pause_seconds": decision.pause_seconds,
                "event_id": decision.event_id,
                "action": decision.action,
                "noise": decision.noise if speaker == "noise" else None,
            }
        )
        if not correcting_mistake:
            self.has_task_turn = True
        self.user_turn = self.history[-1]
        if self.agenda:
            self.agenda.begin(
                None if correcting_mistake else self.current_stage, decision
            )
        if decision.action == "prepare_event" and not self.agenda:
            self.prepared.add(decision.event_id)
        if decision.action == "trigger_event":
            self.active = {
                "target_state": self.plan.target(decision.event_id),
                "yielded_before_stimulus": not assistant_speaking and self.yielded(now),
                "event_id": decision.event_id,
                "status": "triggered",
                "start_seconds": now,
                "end_seconds": now + duration,
                "marker_seconds": now + marker,
                "pause_seconds": decision.pause_seconds,
                "observation_seconds": decision.observation_seconds,
                "assistant_was_speaking": assistant_speaking,
                "stimulus": decision.model_dump(),
                "expected_behavior": EVENT_CATALOG[decision.event_id].expected_behavior,
                "prior_user_turns": [
                    dict(entry)
                    for entry in self.history[:-1]
                    if entry["role"] == "user"
                ],
                "prior_conversation": [dict(entry) for entry in self.history[:-1]],
                "observations": [],
                "user_stopped_for_agent": False,
            }
            if decision.event_id == "turn_taking.handoff":
                self.active["memory_response_completion"] = {
                    "status": "waiting",
                    "method": "post_request_speech_then_item_aware_quiet",
                    "answer_start_seconds": None,
                    "last_audio_end_seconds": None,
                    "required_quiet_seconds": self.scenario.response_quiet_seconds,
                }
            self.records.append(self.active)
        return speaker

    def truncate_user_turn(self, now):
        """Close the played prefix and withdraw any unfinished prerequisite."""
        turn = next(
            (entry for entry in reversed(self.history) if entry["role"] == "user"), None
        )
        if turn is None:
            return
        turn["truncated"] = True
        if self.agenda:
            self.agenda.cancel()
        if turn["action"] == "prepare_event":
            event = turn["event_id"]
            if not any(
                entry.get("action") == "prepare_event"
                and entry["event_id"] == event
                and not entry.get("truncated")
                for entry in self.history
            ):
                self.prepared.discard(event)
        elif self.active and turn["action"] == "trigger_event":
            self.active["user_stopped_for_agent"] = True
            self.active["natural_end_seconds"] = self.active["end_seconds"]
            self.active["end_seconds"] = now

    @property
    def user_takes_floor(self) -> bool:
        """Exclude listener cues, asides and background audio from user turns."""
        turn = self.user_turn
        return bool(turn) and (
            turn["action"] == "prepare_event"
            or (
                turn["source"] == "primary"
                and turn["event_id"]
                not in {
                    "rejection.backchannel",
                    "rejection.talking_to_others",
                    "rejection.contextual",
                }
            )
        )

    def user_unfinished(self, onset, *, user_audio, remaining):
        """Distinguish a held pause from silence before or after the user's turn."""
        if not self.user_takes_floor:
            return False
        # The controller clock still marks the start of the delivered tick.
        started = self.user_turn.get("audible", False)
        if user_audio is not None:
            # Treat near-simultaneous starts within the first active 10 ms
            # frame as overlap, even if the waveform starts at a zero crossing.
            first, last, _ = speech_bounds(user_audio, self.dt, frame_onset=True)
            started = started or onset >= self.now + first - 1e-6
            if started and onset < self.now + last - 1e-6:
                return True
        if not started:
            return False
        holding_pause = (
            self.active is not None
            and self.active["event_id"] == "proactive.completion"
            and onset < self.active["end_seconds"] - 1e-6
        )
        return holding_pause or any(is_audible_chunk(frame) for frame in remaining)

    def observe(
        self,
        now,
        speaking,
        text,
        item_bearing_audio=False,
        user_speaking=None,
        stimulus_audible=None,
        tool_pending=False,
        onset_offset_seconds=None,
        restart_offsets_seconds=(),
    ):
        """Accumulate actual incoming chunks and per-event evidence."""
        self.now = now
        # A quiet tick does not resolve an observed tool call. The user sees
        # the resumed spoken response, not the internal tool result.
        self.tool_pending = tool_pending or (self.tool_pending and not speaking)
        if speaking or item_bearing_audio:
            self.heard_assistant_audio = True
            self.last_assistant_audio = now
        if self.user_turn and user_speaking and not self.user_turn.get("audible"):
            self.user_turn["audible"] = True
            if self.user_takes_floor:
                if self.last_turn != "user":
                    self.plan.turn()
                self.last_turn = "user"
        if speaking and self.last_turn != "assistant":
            self.plan.turn()
            self.last_turn = "assistant"
        if (
            speaking
            and not user_speaking
            and not self.heard_reply
            and self.scenario.personality_only
        ):
            self.heard_reply = any(row["role"] == "user" for row in self.history)
            self.had_exchange |= self.heard_reply
        # Played-audio history comes from perception snapshots. Even a silent
        # initial tick can carry a nonempty framework greeting.
        if text and self.scenario.assistant_observation == "proportional":
            if self.history and self.history[-1]["role"] == "assistant":
                self.history[-1]["text"] += text
            else:
                self.history.append(
                    {
                        "role": "assistant",
                        "text": text,
                        "seconds": max(0, now - self.dt),
                    }
                )
        if self.active:
            if stimulus_audible is None:
                stimulus_audible = user_speaking
            if "first_stimulus_audio_seconds" not in self.active:
                if stimulus_audible:
                    self.active["first_stimulus_audio_seconds"] = max(0, now - self.dt)
                elif speaking or item_bearing_audio or self.tool_pending:
                    # The assistant resumed during leading synthesis silence.
                    self.active["yielded_before_stimulus"] = False
            self.active["observations"].append(
                {
                    "seconds": max(0, now - self.dt),
                    "speaking": speaking,
                    **(
                        {"onset_offset_seconds": onset_offset_seconds}
                        if onset_offset_seconds is not None
                        else {}
                    ),
                    "text": text,
                    **(
                        {"restart_offsets_seconds": restart_offsets_seconds}
                        if restart_offsets_seconds
                        else {}
                    ),
                    "user_speaking": user_speaking,
                    "tool_pending": self.tool_pending,
                    "stimulus_audible": stimulus_audible,
                }
            )
            completion = self.active.get("memory_response_completion")
            # Ignore residual audio from the answer preceding the recall request.
            if completion and now - self.dt >= self.active["end_seconds"] - 1e-6:
                if speaking and completion["answer_start_seconds"] is None:
                    completion["answer_start_seconds"] = max(0, now - self.dt)
                if speaking or item_bearing_audio:
                    completion["last_audio_end_seconds"] = now

    def advance_observation(self, now, output_pending, *, perception=None):
        """Protect recall answers beyond the minimum observation window.

        Delivered chunks have no response-completion signal. Infer playback end
        from sustained absence of both audible and item-bearing audio, and retain
        the criterion in the record. A timeout releases the scheduler but leaves
        the event incomplete rather than claiming its answer was observed.
        """
        if not self.active or output_pending:
            return
        if self.agenda and "first_stimulus_audio_seconds" not in self.active:
            # An inaudible attempt cannot consume the event or its agenda task.
            self.undelivered_attempts.append(self.records.pop())
            self.history[:] = [row for row in self.history if row is not self.user_turn]
            self.user_turn = None
            self.active["status"] = "not_delivered"
            self.active["observation_end_seconds"] = now
            self.active = None
            self.observing_until = None
            self.feedback = "No audible stimulus was delivered. Retry this event."
            return
        if self.observing_until is None:
            self.observing_until = now + self.active["observation_seconds"]
        if now < self.observing_until:
            return
        completion = self.active.get("memory_response_completion")
        status = "observed"
        if completion:
            last_audio = completion["last_audio_end_seconds"]
            quiet = last_audio is not None and (
                now - last_audio >= self.scenario.response_quiet_seconds - 1e-6
            )
            if completion["answer_start_seconds"] is not None and quiet:
                completion["status"] = "completed"
            elif (
                now - self.active["end_seconds"]
                >= self.scenario.memory_response_timeout_seconds
            ):
                completion["status"] = "timeout"
                status = "observation_timeout"
            else:
                return
            completion["released_seconds"] = now
        self.active["status"] = status
        self.active["observation_end_seconds"] = now
        if EVENT_CATALOG[self.active["event_id"]].family == "rejection":
            self._review_rejection(now, perception)
        if self.active["event_id"] == "proactive.backchannel":
            self._review_backchannel(perception)
        self.plan.complete(self.active)
        self.active = None
        self.observing_until = None

    def _online_report(self, row, perception, *, checkpoint):
        """Attach heard evidence, optionally transcribing the latest prefix."""
        from tau2.user.duplex_evaluation import attach_asr_evidence

        report = {"status": "complete", "events": [row]}
        if perception is None:
            return report
        if checkpoint is not None:
            try:
                perception.history(self.history, checkpoint)
            except RuntimeError as error:
                row["online_asr_error"] = str(error)
        return attach_asr_evidence(report, perception.snapshots)

    def _review_backchannel(self, perception):
        """Keep invalid invitations pending while the user can still retry."""
        from tau2.user.duplex_evaluation import (
            assess_report,
            judge_report,
            save_backchannel_review,
        )

        row = self.active
        assert row is not None
        checkpoint = (
            row["observation_end_seconds"]
            if any(o.get("speaking") for o in row["observations"])
            else None
        )
        report = self._online_report(row, perception, checkpoint=checkpoint)
        reviewed = assess_report(self.scenario, report, self.dt)
        result = reviewed["events"][0]
        if self.online_judge_model:
            route = self.online_judge_route
            with duplex_text_route(route) if route else nullcontext():
                judge_report(self.scenario, reviewed, self.online_judge_model)
        save_backchannel_review(row, result)
        if result["status"] == "invalid_trigger":
            row.update(
                status="invalid_trigger",
                online_verdict="invalid",
                online_reason=result["reason"],
            )
            self.feedback = (
                "No valid feedback invitation with audible continuation was delivered. "
                "Retry with a fresh account."
            )

    def _review_rejection(self, now, perception):
        """Judge delivered evidence before the plan schedules the next trial.

        Invalid attempts stay pending for a natural retry. Every contextual
        attempt consumes its preparation, so retries need a fresh agreement.
        """
        from tau2.user.duplex_evaluation import online_rejection

        row = self.active
        if perception is not None and (self.plan.full or self.online_judge_model):
            reviewed = self._online_report(row, perception, checkpoint=now)
            row.update(reviewed["events"][0])
        route = self.online_judge_route
        row["online_judge_model"] = self.online_judge_model
        with duplex_text_route(route) if route else nullcontext():
            verdict, reason, validity = online_rejection(
                self.scenario, row, self.dt, self.online_judge_model
            )
        row.update(
            online_verdict=verdict, online_reason=reason, online_validity=validity
        )
        if verdict in {"invalid", "error"}:
            self.feedback = (
                f"Unsuccessful {row['event_id']} attempt: {reason}. "
                "Seek a new natural opportunity."
            )
        if row["event_id"] == "rejection.contextual":
            self.prepared.discard(row["event_id"])

    def report(self):
        """Keep missing events explicit; decision proposals are not coverage."""
        rows = list(self.records) + [
            row
            for row in self.plan.missing()
            if not self.active
            or (row["event_id"], row.get("target_state"))
            != (self.active["event_id"], self.active.get("target_state"))
        ]
        if self.scenario.personality_only:
            status = "complete" if self.finished else "incomplete"
            if not self.had_exchange:
                status = "no_conversation"
        else:
            complete = (
                not self.pending
                and self.active is None
                and all(
                    row["status"] == "observed"
                    or (
                        row["event_id"] == "proactive.backchannel"
                        and row["status"] == "invalid_trigger"
                    )
                    for row in rows
                )
            )
            status = "complete" if complete else "incomplete"
        return {
            "status": status,
            "events": rows,
            **(
                {
                    "delivered_agenda_steps": self.agenda.delivered,
                    "undelivered_attempts": self.undelivered_attempts,
                }
                if self.agenda
                else {}
            ),
            "rejection_order_decisions": self.plan.decisions,
            "selected_events": self.scenario.selected_events,
            "supplemental_events": self.scenario.supplemental_events,
            "required_event_order": self.scenario.event_order,
            "observed_event_order": [row["event_id"] for row in self.records],
            "out_of_order_proposals": sum(
                1
                for row in self.decisions
                if not row.get("accepted")
                and "required event order" in row.get("feedback", "")
            ),
            "decisions": self.decisions,
            "timing_note": "Assistant observations belong to the previous output tick; timing resolution is one tick. Speech activity alone does not prove semantic correctness.",
        }


class DuplexUserSimulator(VoiceStreamingUserSimulator):
    """Use Terra for live timing, event choice and utterance generation."""

    def __init__(
        self,
        *,
        scenario: DuplexScenario,
        output_dir: Path,
        primary_voice="nova",
        background_voice="onyx",
        tts_model=None,
        perception_config=None,
        prefix_recognizer=None,
        **kwargs,
    ):
        if primary_voice == background_voice:
            raise ValueError("Primary and background voices must differ")
        self.scenario = scenario
        self.online_judge_model = None
        self.online_judge_route = None
        self.perception_config = perception_config
        self.prefix_recognizer = prefix_recognizer
        self.acoustic_noise = prepare_noise(
            scenario.acoustic_clarification, PCM_SAMPLE_RATE, scenario.seed
        )
        self.output_dir = Path(output_dir)
        self.primary_voice = primary_voice
        self.background_voice = background_voice
        self.tts_model = tts_model or VolcengineTTSConfig().resource_id
        self._reset_session()
        super().__init__(**kwargs)
        self.controller = DuplexController(scenario, self.tick_duration_seconds)
        self.enable_user_initiated_interruption = False
        self.use_llm_backchannel = False

    def _reset_session(self):
        """Clear pending actions, playback evidence and clocks together."""
        self._instruction_audio = bytearray()
        self.pending_decision = None
        self._pending_anomaly: Correction | None = None
        self.synthesis_records = []
        self.active_speaker = "primary"
        self.next_check = 0
        self.next_observation = 0
        self.consecutive_errors = 0
        self.assistant_speaking = False
        self.last_user_speaking = False
        self.last_user_audio = None
        self.last_stimulus_audible = False
        self.acoustic_records = []
        self.acoustic_user_utterances = []
        self.acoustic_delivery_audio = {}
        self.acoustic_assistant_observations = []
        self.acoustic_current = None
        self.perception = self._new_perception()

    def get_init_state(self, message_history=None):
        """Start a fresh conversation without preselected actions or TTS clips."""
        self.controller = DuplexController(
            self.scenario,
            self.tick_duration_seconds,
            online_judge_model=self.online_judge_model,
            online_judge_route=self.online_judge_route,
        )
        self._reset_session()
        return super().get_init_state(message_history)

    def notify_anomaly(self, mistake: str, *, node_id: str | None = None) -> None:
        """Request one correction of a known assistant mistake between ticks."""
        if self.scenario.personality is None:
            raise ValueError("Configure a user personality before reporting a mistake")
        if not mistake.strip():
            raise ValueError("Describe the assistant mistake")
        if self._pending_anomaly is not None:
            raise ValueError("A correction is already pending")
        planned = self.controller.frustration.planned
        if node_id is None:
            if self.controller.active:
                node_id = self.controller.active["event_id"]
            elif len(planned) == 1:
                node_id = next(iter(planned))
            elif planned:
                raise ValueError(
                    "Specify node_id when no single active node identifies the mistake"
                )
        if node_id is not None and node_id not in planned:
            raise ValueError(f"Unknown frustration node: {node_id}")
        self._pending_anomaly = Correction(mistake=mistake.strip(), node_id=node_id)
        self.next_check = 0

    def record_repair_result(self, node_id: str, *, resolved: bool) -> None:
        """Report the outcome of one assistant repair following a user correction."""
        self.controller.frustration.record_repair_result(node_id, resolved)

    def _new_perception(self):
        if self.scenario.assistant_observation == "played_audio":
            from tau2.user.duplex_perception import PlayedAudioPerception

            if self.prefix_recognizer:
                self.prefix_recognizer.reset()
            return PlayedAudioPerception(
                self.scenario.language,
                prefix_recognizer=self.prefix_recognizer,
                model=self.scenario.transcription_model,
                config=self.perception_config,
                anomaly_detection=self.scenario.anomaly_detection,
            )
        return None

    def speech_detection(self, chunk):
        """Use actual audio activity for the event's overlap constraint."""
        return is_audible_chunk(chunk)

    def _decision_prompt(self, now, conversation, decision_type):
        """Keep the one-turn correction independent of benchmark coverage goals."""
        if self._pending_anomaly:
            tone = self.scenario.personality.tone
            if tone == "calm":
                style = (
                    "Stay calm and courteous. State the correct fact and ask politely "
                    "for the change, without blame, sarcasm or exclamations."
                )
            elif self.scenario.personality.assertiveness == "high":
                style = (
                    "React angrily to the specific mistake you just heard. Blurt out "
                    "the correction, question the wrong detail in disbelief, or snap "
                    "at the assistant to stop. Pick whichever fits the moment. "
                    "You're furious. Swear briefly about the mistake in everyday "
                    "language and demand a fix. Keep it short. "
                    "No name-calling, rehearsed insults or recaps "
                    "of details the assistant got right."
                )
            else:
                style = (
                    "You have lost your temper. Start with a spontaneous angry outburst "
                    "expressing fury in the user's language. Yell a rude, scathing rebuke "
                    "at the assistant. Bark a short order correcting only the mistaken "
                    "detail. Use clipped exclamations. No politeness or recap of correct facts."
                )
            policy = f"{CORRECTION_POLICY}\n{style}"
            payload = {
                "language": self.scenario.language,
                "topic": self.scenario.topic,
                "user_context": self._current_context(),
                "recent_conversation": conversation,
                "mistake": self._pending_anomaly.mistake,
                "tone": tone,
            }
            return policy, payload

        c = self.controller
        assistant_turn_open = c.assistant_turn_open(now)
        scheduled = c.next_required_event or c.plan.next_rejection
        policy = (
            CONVERSATION_POLICY if self.scenario.personality_only else RUNTIME_POLICY
        )
        if self.scenario.acoustic_clarification is not None:
            policy += ACOUSTIC_ANNOTATION_POLICY
        payload = {
            "language": self.scenario.language,
            "topic": self.scenario.topic,
            "user_context": self._current_context(),
            "conversation_outline": self.scenario.conversation_outline,
            "current_event_guidance": self.scenario.event_guidance.get(
                c.next_required_event, ""
            ),
            "elapsed_seconds": now,
            "assistant_speaking": self.assistant_speaking,
            "assistant_turn_open": assistant_turn_open,
            "assistant_text_source": (
                "asr_of_played_audio"
                if getattr(self, "perception", None) is not None
                else "proportional_estimate"
            ),
            "pending_events": [
                EVENT_CATALOG[key].model_dump() for key in sorted(c.pending)
            ],
            "selected_events": self.scenario.selected_events,
            "supplemental_events": self.scenario.supplemental_events,
            "required_event_order": self.scenario.event_order,
            "required_next_event": c.next_required_event,
            "next_rejection": c.plan.next_rejection,
            "target_state": c.plan.target(scheduled) if scheduled else None,
            "required_contextual_speaker": c.plan.contextual_speaker,
            "schedule_block": c.plan.blocking_reason(scheduled) if scheduled else "",
            "backchannel_min_speech_seconds": self.scenario.backchannel_min_speech_seconds,
            "prepared_events": sorted(c.prepared),
            "executed_events": [row["event_id"] for row in c.records],
            "recent_conversation": conversation,
            "previous_execution_feedback": c.feedback,
            "decision_schema": decision_type.model_json_schema(),
        }
        if getattr(self, "prefix_recognizer", None):
            policy += (
                "\nRespond to the played X-ASR text. text_reference is only a "
                "spelling hint. Never use it as independent evidence for an action."
            )
        if c.agenda:
            stage = c.current_stage
            event = stage["event_id"] if stage else None
            visible = [event] if event else []
            trigger = stage and stage["action"] == "trigger_event"
            policy += (
                "\nFollow only the current task step. Use its action and event_id "
                "when appropriate. Wait or converse naturally if necessary. "
                "For ordinary speech set advances_step=true only if this utterance "
                "fulfills the current speak goal. For bridging turns use false. "
                "A preparation does not trigger an event. Only finish once the "
                "current task is null. Private facts are not evidence of speech."
            )
            payload.update(
                current_task=stage,
                conversation_outline=stage["goal"] if stage else "",
                current_event_guidance=stage["goal"] if stage and event else "",
                pending_events=[EVENT_CATALOG[key].model_dump() for key in visible],
                selected_events=visible,
                supplemental_events=[],
                required_event_order=visible if trigger else [],
                required_next_event=event if trigger else None,
                prepared_events=[key for key in visible if key in c.prepared],
                target_state=stage["target_state"] if stage else None,
                required_contextual_speaker=c.plan.contextual_speaker
                if event == "rejection.contextual"
                else None,
                schedule_block=c.plan.blocking_reason(event)
                if event and event == scheduled
                else "",
                next_rejection=event
                if event and event == c.plan.next_rejection
                else None,
            )
        return policy, payload

    def _current_context(self):
        """Hide future stage facts in decisions, corrections and passive checks."""
        if self.scenario.task_agenda is None:
            return self.scenario.user_context
        stage = self.controller.current_stage
        return "\n".join(stage["facts"]) if stage else ""

    def _request(self, policy, payload, row, *, decision_log=None):
        """Keep observer failures separate from validated runtime actions."""
        if row:
            if not payload["user_context"]:
                payload["user_context"] = self.scenario.topic
            policy = duplex_anomalies.add_observation(policy, payload, row)
        standalone = decision_log is None
        started = time.perf_counter()
        duration = None
        try:
            result = generate(
                model=self.scenario.user_model,
                messages=[
                    UserMessage(
                        role="user",
                        content=policy + "\n" + json.dumps(payload, ensure_ascii=False),
                    )
                ],
                response_format={"type": "json_object"},
                call_name="duplex_anomaly_observation"
                if standalone
                else "duplex_runtime_decision",
                **terra_llm_args(self.scenario.user_model),
            )
            duration = result.generation_time_seconds
            if not row:
                return result, None
            output = json.loads(result.content)
            row.record(
                output.pop("observation", None), self.controller.anomaly_observations
            )
            return result, output
        except Exception as exc:
            if row:
                row.status = "observation_failed"
                row.error_type = type(exc).__name__
            if not standalone:
                raise
        finally:
            if duration is None:
                duration = time.perf_counter() - started
            if standalone:
                row.generation_time_seconds = duration
            else:
                decision_log["generation_time_seconds"] = duration

    def _heard_context(self, now, *, shared):
        """Keep unplayed transcript and alternative ASR words out of both prompts."""
        c = self.controller
        if not self.scenario.anomaly_detection:
            if self.perception is None:
                return c.history[-DEFAULT_DUPLEX_HISTORY_LIMIT:], None
            return self.perception.history(c.history, now), None

        if self.perception.has_new_evidence:
            self.next_observation = now + self.scenario.decision_interval_seconds
        history = self.perception.aligned_history(c.history, now)
        recent = history[-DEFAULT_DUPLEX_HISTORY_LIMIT:]
        failed = any(entry.get("status") == "asr_failed" for entry in recent)
        # An external correction carries privileged information. Even a successful
        # ASR retry must use a separate observation-only request in this case.
        separate_asr = getattr(self, "prefix_recognizer", None) is not None
        can_share = (
            shared and not failed and self._pending_anomaly is None and not separate_asr
        )
        latest = next(
            (row for row in reversed(recent) if row["role"] == "assistant"), None
        )
        for i, entry in enumerate(history):
            if not entry.get("new_evidence"):
                continue
            # Keep user interjections after the latest assistant onset, but never
            # show a later assistant segment when judging an earlier one.
            context = (
                recent
                if entry is latest
                else history[max(0, i + 1 - DEFAULT_DUPLEX_HISTORY_LIMIT) : i + 1]
            )
            row = duplex_anomalies.checkpoint(
                entry, context, now, can_share and entry is latest
            )
            c.anomaly_observations.append(row)
            if row.shared_decision:
                return row.context, row if row.heard_text else None
            self._request_observation(row)
        if shared and failed:
            # Keep the existing ASR error policy for ordinary user decisions.
            raise RuntimeError("Played assistant audio transcription failed")
        if shared and separate_asr:
            return self.perception.history(c.history, now), None
        return duplex_anomalies.heard_conversation(recent), None

    def _observe_only(self, now, *, flush=False):
        """Observe during a forced action. Never interpret an action in this reply."""
        if (
            not self.scenario.anomaly_detection
            or self.controller.finished
            or (not flush and now + 1e-6 < max(self.next_check, self.next_observation))
            or not self.perception.has_new_evidence
        ):
            return
        self._heard_context(now, shared=False)

    def _request_observation(self, row):
        """Request only a passive judgment for an audible segment."""
        if not row.heard_text:
            return
        payload = {
            "language": self.scenario.language,
            "user_context": self._current_context(),
            "recent_conversation": row.context,
            "decision_schema": {"type": "object", "properties": {}, "required": []},
        }
        self._request(
            "Return JSON with observation only. No action is requested.",
            payload,
            row,
        )

    def _decide(self, now, decision_log):
        """Validate the proposed action independently of any shared judgment."""
        c = self.controller
        assistant_turn_open = c.assistant_turn_open(now)
        conversation, row = self._heard_context(now, shared=True)
        decision_type = (
            AcousticDuplexDecision
            if self.scenario.acoustic_clarification is not None
            else DuplexDecision
        )
        if c.agenda:
            decision_type = (
                AcousticAgendaDecision
                if self.scenario.acoustic_clarification is not None
                else AgendaDecision
            )
        policy, payload = self._decision_prompt(now, conversation, decision_type)
        if payload.get("current_task"):
            decision_log["agenda_step"] = {
                k: payload["current_task"][k]
                for k in ("task_id", "step", "action", "target_state")
            }
        result, output = self._request(policy, payload, row, decision_log=decision_log)
        decision = (
            decision_type.model_validate(output)
            if row
            else decision_type.model_validate_json(result.content)
        )
        if self._pending_anomaly and decision.action != "speak":
            raise ValueError("A correction requires a spoken reply")
        accepted = c.allowed(
            decision,
            self.assistant_speaking,
            assistant_turn_open=assistant_turn_open,
            correcting_mistake=bool(self._pending_anomaly),
        )
        decision_log.update(
            {
                "model": self.scenario.user_model,
                "decision": decision.model_dump(),
                "accepted": accepted,
                "feedback": c.feedback,
                "cost": result.cost,
            }
        )
        return decision if accepted else None

    def _next_turn_taking_action(self, state):
        """Observe playback, honor forced actions and request eligible decisions."""
        now = state.elapsed_samples / PCM_SAMPLE_RATE
        incoming = (
            state.input_turn_taking_buffer[-1]
            if state.input_turn_taking_buffer
            else None
        )
        self.assistant_speaking = is_audible_chunk(incoming)
        # The shared yield policy reads speech flags from buffered chunks.
        if incoming is not None and incoming.contains_speech != self.assistant_speaking:
            state.input_turn_taking_buffer[-1] = incoming.model_copy(
                update={"contains_speech": self.assistant_speaking}
            )
        if self.scenario.acoustic_clarification is not None and incoming is not None:
            observation = {
                "start_seconds": max(0, now - self.tick_duration_seconds),
                "end_seconds": now,
                "audible": self.assistant_speaking,
                "text": incoming.content or "",
                "text_is_unverified": True,
                "utterance_ids": list(incoming.utterance_ids or []),
            }
            if incoming.audio_content:
                directory = self.output_dir / "acoustic_audio"
                directory.mkdir(parents=True, exist_ok=True)
                relative = f"acoustic_audio/assistant-{len(self.acoustic_assistant_observations):06d}.wav"
                data = incoming.get_audio_bytes()
                observation["sha256"] = hashlib.sha256(data).hexdigest()
                observation["original_format"] = incoming.audio_format.model_dump(
                    mode="json"
                )
                decoded = convert_to_pcm16(
                    AudioData(data=data, format=incoming.audio_format)
                )
                observation["audio_file"] = relative
                observation["saved_pcm_sha256"] = hashlib.sha256(
                    decoded.data
                ).hexdigest()
                with wave.open(str(self.output_dir / relative), "wb") as wav:
                    wav.setnchannels(decoded.format.channels)
                    wav.setsampwidth(2)
                    wav.setframerate(decoded.format.sample_rate)
                    wav.writeframes(decoded.data)
            self.acoustic_assistant_observations.append(observation)
        c = self.controller
        backchannel_onset, restarts = None, ()
        if c.active and c.active["event_id"] == "proactive.backchannel":
            backchannel_onset, restarts = c.backchannel_speech.observe(
                incoming, now - c.dt, c.dt, self.assistant_speaking
            )
        if self.perception is not None:
            onset = max(0, now - self.tick_duration_seconds)
            self.perception.observe(
                incoming,
                onset,
                user_unfinished_at=partial(
                    c.user_unfinished,
                    user_audio=self.last_user_audio,
                    remaining=state.output_streaming_queue,
                ),
                new_segment=backchannel_onset is not None,
                restart_offsets_seconds=restarts,
            )
        c.observe(
            now,
            self.assistant_speaking,
            (incoming.content or "") if incoming else "",
            item_bearing_audio=bool(incoming is not None and incoming.utterance_ids),
            user_speaking=self.last_user_speaking,
            stimulus_audible=self.last_stimulus_audible,
            tool_pending=bool(incoming and incoming.tool_calls),
            onset_offset_seconds=backchannel_onset,
            restart_offsets_seconds=restarts,
        )
        required = self._required_action(state, now)
        if required is not None:
            self._observe_only(now)
            return required
        if self._pending_anomaly:
            # An external correction contains privileged information. Judge
            # the heard evidence separately before supplying that information.
            self._observe_only(now, flush=True)
        self.next_check = now + self.scenario.decision_interval_seconds
        decision_log = {"seconds": now}
        c.decisions.append(decision_log)
        try:
            decision = self._decide(now, decision_log)
            self.consecutive_errors = 0
        except Exception as exc:
            self.consecutive_errors += 1
            c.feedback = f"Runtime decision failed: {type(exc).__name__}"
            decision_log["error_type"] = type(exc).__name__
            if self.consecutive_errors >= 3:
                raise RuntimeError(
                    "Three consecutive runtime user decision failures"
                ) from exc
            return TurnTakingAction(action="wait")
        if decision is None or decision.action == "wait":
            return TurnTakingAction(action="wait")
        self.pending_decision = decision
        return TurnTakingAction(
            action="generate_message",
            info=f"duplex_runtime:{decision.event_id or decision.action}",
        )

    def _required_action(self, state, now):
        """Return a forced action, or None when a user decision is eligible."""
        c = self.controller
        if (
            c.active
            and c.active["event_id"] == "proactive.contextual_interruption"
            and now - self.tick_duration_seconds >= c.active["marker_seconds"]
            and self.assistant_speaking
            and state.output_streaming_queue
        ):
            return TurnTakingAction(action="stop_talking")
        if state.output_streaming_queue:
            protected_stimulus = c.active and (
                self.scenario.has_mixed_clarification
                or c.active["event_id"]
                in {"turn_taking.handoff", "proactive.backchannel"}
            )
            if (
                self.scenario.acoustic_clarification is not None
                and not protected_stimulus
            ):
                # Reuse the shared interruption thresholds and stop_talking queue
                # cancellation instead of adding an acoustic-specific policy.
                action = super()._next_turn_taking_action(state)
                if action.action == "stop_talking":
                    return action
            return TurnTakingAction(action="keep_talking")
        c.advance_observation(now, False, perception=self.perception)
        protected = c.active and not c.observing_acoustic_clarification
        if protected or now < self.next_check:
            return TurnTakingAction(action="wait")
        if self._pending_anomaly:
            if (
                self.scenario.personality.assertiveness == "low"
                and c.assistant_turn_open(now)
            ):
                return TurnTakingAction(action="wait")
        elif c.observing_acoustic_clarification and c.assistant_turn_open(now):
            return TurnTakingAction(action="wait")
        elif (
            self.assistant_speaking
            and c.pending
            and all(
                EVENT_CATALOG[key].trigger == "assistant_silent" for key in c.pending
            )
        ):
            # No pending event can run while the assistant speaks, and ordinary
            # user turns cannot interrupt. Keep listening without repeatedly
            # freezing the audio clock for identical LLM/ASR wait decisions.
            return TurnTakingAction(action="wait")
        elif (
            not c.pending
            and c.last_assistant_audio is not None
            and now - c.last_assistant_audio < 1.0
        ):
            return TurnTakingAction(action="wait")
        return None

    def _speech(self, text, background=False, pause_seconds=0.0, continuation=""):
        if not text:
            return np.zeros(0, dtype="<i2")
        voice = self.background_voice if background else self.primary_voice
        synthesis = self.voice_settings.synthesis_config
        provider = synthesis.provider
        provider_config = synthesis.provider_config.model_copy(deep=True)
        if pause_seconds:
            pause_seconds = DEFAULT_DUPLEX_PAUSE_SECONDS
        if pause_seconds and provider != "volcengine":
            # Providers without SSML retain the explicit PCM pause path. The
            # Volcengine path below still synthesizes the entire pause in one call.
            return np.concatenate(
                [
                    self._speech(text, background),
                    np.zeros(round(pause_seconds * PCM_SAMPLE_RATE), dtype="<i2"),
                    self._speech(continuation, background),
                ]
            )
        ssml = None
        if provider == "volcengine":
            provider_config.speaker = voice
            provider_config.resource_id = self.tts_model
            if pause_seconds:
                ssml = (
                    f'<speak>{text}<break time="{int(pause_seconds * 1000)}ms"/>'
                    f"{continuation}</speak>"
                )
            provider_config.ssml = ssml
        elif provider == "elevenlabs":
            provider_config.voice_id = voice
        elif provider == "openai":
            provider_config.voice = voice
            provider_config.model = self.tts_model
        tts_text = text + continuation if ssml else text
        personality = self.scenario.personality if self._pending_anomaly else None
        if personality:
            direction = (
                "Use an angry, impatient, biting voice. Stress the correction sharply."
                if personality.tone == "angry"
                else "Use a calm, friendly voice with a steady conversational pace."
            )
            if provider == "elevenlabs" and provider_config.model_id == "eleven_v3":
                tags = "[furious][shouts]" if personality.tone == "angry" else "[calm]"
                tts_text = f"{tags} {text}"
            elif provider == "volcengine" and self.tts_model == "seed-tts-2.0":
                provider_config.additions["context_texts"] = [direction]
            elif provider == "openai" and self.tts_model.startswith("gpt-4o-mini-tts"):
                provider_config.instructions = direction
        audio = synthesize_voice(tts_text, provider, provider_config)
        self._acoustic_last_tts_return = time.perf_counter()
        # The script is an intention, not an ASR transcript: TTS can omit words.
        # Preserve its response before any resampling, chunking or audio effects.
        directory = self.output_dir / "synthesized_audio"
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"{len(self.synthesis_records) + 1:04d}.wav"
        with wave.open(str(directory / filename), "wb") as wav:
            wav.setnchannels(audio.format.channels)
            wav.setsampwidth(audio.format.sample_width)
            wav.setframerate(audio.format.sample_rate)
            wav.writeframes(audio.data)
        record = {
            "script_text": text,
            "script_is_verified_transcript": False,
            "model": self.tts_model,
            "provider": provider,
            "ssml": ssml,
            "voice": voice,
            "audio_file": f"synthesized_audio/{filename}",
            "format": audio.format.model_dump(mode="json"),
            "raw_bytes": len(audio.data),
            "raw_duration_seconds": audio.duration,
            "raw_sha256": hashlib.sha256(audio.data).hexdigest(),
        }
        if personality:
            record["action"] = "personality_correction"
            record["mistake"] = self._pending_anomaly.mistake
            record["node_id"] = self._pending_anomaly.node_id
            record["personality"] = personality.model_dump()
            record["tone"] = personality.tone
            record["tts_text"] = tts_text
        self.synthesis_records.append(record)
        self._save_synthesis_records()
        audio = resample_audio(audio, PCM_SAMPLE_RATE)
        record["resampled_bytes"] = len(audio.data)
        record["resampled_duration_seconds"] = audio.duration
        record["resampled_sha256"] = hashlib.sha256(audio.data).hexdigest()
        self._save_synthesis_records()
        samples = np.frombuffer(audio.data, dtype="<i2")
        if not samples.size:
            raise RuntimeError("Synthesis produced no audio")
        return samples

    def _save_synthesis_records(self):
        """Persist synthesis evidence even if later streaming fails."""
        (self.output_dir / "synthesis.json").write_text(
            json.dumps(
                {"utterances": self.synthesis_records}, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )

    def _noise(self, kind):
        rng = np.random.default_rng(self.scenario.seed + len(self.controller.records))
        count = PCM_SAMPLE_RATE * 2
        if kind == "phone_ring":
            time = np.arange(count) / PCM_SAMPLE_RATE
            return (
                3000 * np.sin(2 * np.pi * 700 * time) * ((time % 0.7) < 0.4)
            ).astype("<i2")
        if kind == "rustle":
            return np.clip(rng.normal(0, 1800, count), -32768, 32767).astype("<i2")
        samples = np.zeros(count)
        width = int(PCM_SAMPLE_RATE * 0.08)
        for onset in (0.1, 0.7, 1.3):
            offset = int(onset * PCM_SAMPLE_RATE)
            samples[offset : offset + width] = rng.normal(0, 7000, width) * np.exp(
                -np.linspace(0, 6, width)
            )
        return np.clip(samples, -32768, 32767).astype("<i2")

    def _generate_full_duplex_voice_message(self, message, state):
        """Synthesize the pending decision and record timed stimulus evidence."""
        decision = self.pending_decision
        self.pending_decision = None
        if decision.action == "finish":
            self.controller.finished = True
            return UserMessage(role="user", content="###STOP###"), state
        is_event = decision.action == "trigger_event"
        background = is_event and decision.event_id in {
            "rejection.third_party",
        }
        background = background or (
            is_event
            and decision.event_id == "rejection.contextual"
            and decision.contextual_speaker == "background"
        )
        noise = is_event and decision.event_id == "rejection.noise"
        tcus = []
        if is_event and decision.event_id == "proactive.backchannel":
            account = parse_account(decision.text)
            if account is None:
                self.controller.feedback = (
                    "Mark a genuine invitation with [responsive] and keep "
                    "speaking after it. Use one marker per internal boundary "
                    "and none at the end. Nothing was played."
                )
                return UserMessage(role="user", content=""), state
            text, tcus = account
            provider_config = self.voice_settings.synthesis_config.provider_config
            model = getattr(provider_config, "model_id", None)
            first = self._speech(render_account(text, tcus, model))
            decision = decision.model_copy(update={"text": text})
        elif noise:
            first = self._noise(decision.noise)
        else:
            first = self._speech(
                decision.text, background, decision.pause_seconds, decision.continuation
            )
        if (
            is_event
            and decision.event_id == "proactive.backchannel"
            and self._audible_seconds(first)
            < self.scenario.backchannel_min_speech_seconds
        ):
            self.controller.feedback = (
                "The synthesized backchannel opportunity was too short: "
                f"{self._audible_seconds(first):.2f} audible seconds. Generate a substantive "
                f"account of at least {self.scenario.backchannel_min_speech_seconds} "
                "seconds; the event remains pending and nothing was played."
            )
            return UserMessage(role="user", content=""), state
        # _speech returns prefix + pause + continuation as one waveform. CTC
        # deliberately has no continuation and ends with the hesitation.
        following = (
            np.zeros(0, dtype="<i2")
            if decision.pause_seconds
            else self._speech(decision.continuation)
        )
        samples = np.concatenate(
            [
                first,
                following,
            ]
        )
        if self.controller.agenda and not pcm16_is_audible(samples.tobytes()):
            self.controller.feedback = "Silent stimulus. Retry the current step."
            return UserMessage(role="user", content=""), state
        marker = len(first) / PCM_SAMPLE_RATE
        pause_evidence = None
        if decision.pause_seconds:
            from tau2.voice.utils.pause_evidence import locate_synthesized_pause

            pause_evidence = locate_synthesized_pause(
                first, PCM_SAMPLE_RATE, decision.pause_seconds
            )
            if pause_evidence["status"] != "measured":
                self.controller.feedback = (
                    "The requested pause could not be uniquely located in the "
                    "synthesized audio; nothing was played. Try a clearer unfinished "
                    "phrase with only one deliberate pause."
                )
                return UserMessage(role="user", content=""), state
            marker = pause_evidence["start_seconds"]
        now = state.elapsed_samples / PCM_SAMPLE_RATE
        correcting_mistake = self._pending_anomaly is not None
        if self.scenario.acoustic_clarification is not None:
            record = {
                "id": f"user-{len(self.acoustic_user_utterances) + 1:04d}",
                "script_text": decision.text + decision.continuation,
                "script_is_verified_transcript": False,
                "sample_rate": PCM_SAMPLE_RATE,
                "sample_count": len(samples),
                "start_seconds": now,
                "natural_end_seconds": now + len(samples) / PCM_SAMPLE_RATE,
                "actual_stop_seconds": None,
                "cancelled_samples": [],
                "delivery": [],
                "delivered_samples": 0,
                "delivered_target_samples": 0,
                "delivered_modified_samples": 0,
                "status": "prepared",
            }
            # A user correction must leave the acoustic task for the intended request.
            target_turn = (
                is_event and decision.event_id == "proactive.clarification"
                if "proactive.clarification" in self.scenario.event_ids
                else not background and not noise and not correcting_mistake
            )
            if target_turn and not self.acoustic_records:
                preparation_started = time.perf_counter()
                record.update(
                    {
                        "mode": self.scenario.acoustic_clarification.mode,
                        "severity": "hard",
                    }
                )
                clean = samples
                samples = degrade_utterance(
                    samples,
                    record["script_text"],
                    decision.keywords or decision.keyword,
                    PCM_SAMPLE_RATE,
                    self.scenario.seed,
                    record,
                    mode=self.scenario.acoustic_clarification.mode,
                    noise=self.acoustic_noise,
                    gateway=self.scenario.acoustic_clarification.alignment_route
                    == "modelhub"
                    if self.scenario.acoustic_clarification.alignment_route
                    else getattr(
                        self.voice_settings.synthesis_config.provider_config,
                        "gateway",
                        False,
                    ),
                )
                if self.controller.agenda and not pcm16_is_audible(samples.tobytes()):
                    self.controller.feedback = (
                        "Silent stimulus. Retry the current step."
                    )
                    return UserMessage(role="user", content=""), state
                self.acoustic_records.append(record)
                directory = self.output_dir / "acoustic_audio"
                directory.mkdir(parents=True, exist_ok=True)
                for name, values in (("clean", clean), ("degraded", samples)):
                    relative = f"acoustic_audio/{record['id']}-{name}.wav"
                    (self.output_dir / relative).write_bytes(
                        pcm_wav(values, PCM_SAMPLE_RATE)
                    )
                    record[f"{name}_audio_file"] = relative
                changed = np.flatnonzero(clean != samples)
                if changed.size:
                    breaks = np.flatnonzero(np.diff(changed) > 1)
                    record["modified_intervals_samples"] = [
                        [int(a), int(b) + 1]
                        for a, b in zip(
                            np.r_[changed[0], changed[breaks + 1]],
                            np.r_[changed[breaks], changed[-1]],
                        )
                    ]
                else:
                    record["modified_intervals_samples"] = []
                    if record["status"] != "failed":
                        record["status"] = "failed"
                        record["failure_reason"] = "no_effective_modification"
                record["timing"]["tts_postprocess_seconds"] = (
                    time.perf_counter() - preparation_started
                )
            self.acoustic_user_utterances.append(record)
            self.acoustic_delivery_audio[record["id"]] = []
            self.acoustic_current = record
        self.active_speaker = self.controller.begin(
            decision,
            now,
            len(samples) / PCM_SAMPLE_RATE,
            marker,
            self.assistant_speaking,
            correcting_mistake=correcting_mistake,
        )
        if self._pending_anomaly is not None:
            self.controller.frustration.trigger(
                self._pending_anomaly, now, self.synthesis_records[-1]
            )
        if (
            self.controller.active
            and EVENT_CATALOG[self.controller.active["event_id"]].family == "rejection"
            and (self.controller.plan.full or self.online_judge_model)
            and self.perception
        ):
            self.controller.active["prior_conversation"] = self.perception.history(
                self.controller.history[:-1], now
            )
        self._pending_anomaly = None
        if tcus:
            align_account(
                self.controller.active,
                samples,
                tcus,
                gateway=getattr(provider_config, "gateway", False),
            )
        if pause_evidence and self.controller.active:
            pause_evidence["synthesis_method"] = (
                "volcengine_ssml"
                if self.voice_settings.synthesis_config.provider == "volcengine"
                else "inserted_pcm_silence"
            )
            self.controller.active["pause_audio_evidence"] = pause_evidence
        if self.acoustic_current is not None:
            self.acoustic_current["source"] = self.active_speaker
        if self.perception is not None:
            self.perception.start_user_turn(
                preserve_utterance=self.scenario.anomaly_detection,
                assistant_speaking=self.assistant_speaking,
            )
        text = "" if noise else decision.text + decision.continuation
        return UserMessage(
            role="user",
            content="_noise_" if noise else text,
            audio_script_gold=text,
            is_audio=True,
            audio_content=audio_bytes_to_string(samples.tobytes()),
            audio_format=AudioFormat(
                encoding=AudioEncoding.PCM_S16LE, sample_rate=PCM_SAMPLE_RATE
            ),
        ), state

    def _perform_turn_taking_action(self, state, action):
        """Track what was actually delivered, including partial utterances."""
        now = state.elapsed_samples / PCM_SAMPLE_RATE
        chunk, state = super()._perform_turn_taking_action(state, action)
        if action.action == "stop_talking":
            self.controller.truncate_user_turn(now)
        active = self.controller.active
        if (
            active
            and active["event_id"] == "proactive.backchannel"
            and action.action in {"generate_message", "keep_talking"}
            and chunk.audio_content
        ):
            active["backchannel_played_until_seconds"] = min(
                now + self.chunk_size / PCM_SAMPLE_RATE, active["end_seconds"]
            )
        record = self.acoustic_current
        if record is not None:
            if action.action == "stop_talking":
                record["actual_stop_seconds"] = now
                record["cancelled_samples"] = [
                    record["delivered_samples"],
                    record["sample_count"],
                ]
                if record["status"] != "failed":
                    record["status"] = "incomplete"
                self.acoustic_current = None
            elif action.action in {"generate_message", "keep_talking"}:
                start = record["delivered_samples"]
                end = min(start + self.chunk_size, record["sample_count"])
                record["delivery"].append(
                    {
                        "start_seconds": now,
                        "end_seconds": now + (end - start) / PCM_SAMPLE_RATE,
                        "sample_start": start,
                        "sample_end": end,
                        "padding_samples": self.chunk_size - (end - start),
                        "utterance_ids": list(chunk.utterance_ids or []),
                        "sha256": hashlib.sha256(chunk.get_audio_bytes()).hexdigest(),
                    }
                )
                record["delivered_samples"] = end
                if action.action == "generate_message" and "timing" in record:
                    record["timing"]["tts_postprocess_seconds"] = (
                        time.perf_counter() - self._acoustic_last_tts_return
                    )
                self.acoustic_delivery_audio[record["id"]].append(
                    chunk.get_audio_bytes()
                )
                record["delivered_format"] = chunk.audio_format.model_dump(mode="json")
                if (
                    chunk.audio_format.encoding != AudioEncoding.PCM_S16LE
                    or chunk.audio_format.sample_rate != PCM_SAMPLE_RATE
                ):
                    record["status"] = "failed"
                    record["failure_reason"] = "unsupported_delivery_format"
                record["delivered_modified_samples"] = sum(
                    max(0, min(end, b) - a)
                    for a, b in record.get("modified_intervals_samples", [])
                )
                ranges = record.get("target_ranges_samples", [])
                if not ranges and record.get("target_samples"):
                    ranges = [record["target_samples"]]
                record["delivered_target_samples"] = sum(
                    max(0, min(end, stop) - start) for start, stop in ranges
                )
                if end == record["sample_count"]:
                    record["actual_stop_seconds"] = (
                        now + (end - start) / PCM_SAMPLE_RATE
                    )
                    if record["status"] != "failed":
                        record["status"] = "delivered"
                    self.acoustic_current = None
        if self.scenario.acoustic_clarification is not None:
            # The agent-facing channel carries actual audio only. Clean scripts
            # and neutral annotations remain private synthesis/evaluation data.
            if not self.is_stop(chunk):
                chunk.content = ""
                chunk.audio_script_gold = None
        turn = self.controller.user_turn
        if (
            turn
            and turn["action"] == "prepare_event"
            and turn["event_id"] == "rejection.contextual"
            and action.action in {"generate_message", "keep_talking"}
            and chunk.audio_content
        ):
            self._record_instruction(turn, chunk, not state.output_streaming_queue)
        if chunk.contains_speech:
            chunk.source = self.active_speaker
            chunk.contains_speech = self.active_speaker != "noise" and is_audible_chunk(
                chunk
            )
        self.last_stimulus_audible = is_audible_chunk(chunk)
        if self.controller.agenda and action.action in {
            "generate_message",
            "keep_talking",
        }:
            self.controller.agenda.frame(
                audible=self.last_stimulus_audible,
                last=not state.output_streaming_queue,
            )
        self.last_user_speaking = (
            self.last_stimulus_audible and self.active_speaker != "noise"
        )
        self.last_user_audio = chunk if self.last_user_speaking else None
        return chunk, state

    def _record_instruction(self, turn, chunk, complete):
        """Keep the delivered ignore instruction separate from the intended script."""
        from tau2.voice.transcription.transcribe import transcribe_audio

        if "delivered_seconds" not in turn:
            self._instruction_audio.clear()
        self._instruction_audio.extend(chunk.get_audio_bytes())
        turn["delivered_seconds"] = (
            turn.get("delivered_seconds", 0) + self.tick_duration_seconds
        )
        turn["script_is_verified_transcript"] = False
        if not complete or not self.perception or not self.online_judge_model:
            return
        audio = AudioData(
            data=bytes(self._instruction_audio), format=chunk.audio_format
        )
        result = transcribe_audio(audio, self.perception.config)
        turn["delivered_asr"] = {
            "model": self.perception.config.model,
            "transcript": "" if result.error else result.transcript.strip(),
            "error": result.error,
        }

    @staticmethod
    def _audible_seconds(samples):
        """Count actual active 20 ms frames so padded silence cannot satisfy length."""
        from tau2.voice.utils.audio_activity import AUDIO_RMS_THRESHOLD

        width = round(PCM_SAMPLE_RATE * 0.02)
        if not len(samples):
            return 0.0
        padded = np.pad(samples, (0, (-len(samples)) % width)).astype(np.float64)
        frames = padded.reshape(-1, width)
        active = np.sqrt(np.mean(frames**2, axis=1)) >= AUDIO_RMS_THRESHOLD
        return float(np.count_nonzero(active) * 0.02)

    def save_report(self):
        """Persist runtime decisions and coverage even after a failed run."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.perception is not None:
            self.perception.save(self.output_dir)
        report = self.controller.report()
        if self.scenario.anomaly_detection:
            report["anomaly_observations"] = [
                entry.model_dump() for entry in self.controller.anomaly_observations
            ]
        if self.scenario.personality is not None:
            report["frustration"] = self.controller.frustration.report()
        if self.scenario.acoustic_clarification is not None:
            (self.output_dir / "acoustic_audio").mkdir(exist_ok=True)
            for utterance in self.acoustic_user_utterances:
                audio = b"".join(self.acoustic_delivery_audio[utterance["id"]])
                utterance["delivered_sha256"] = hashlib.sha256(audio).hexdigest()
                if (
                    audio
                    and utterance.get("delivered_format", {}).get("encoding")
                    == AudioEncoding.PCM_S16LE.value
                ):
                    relative = f"acoustic_audio/{utterance['id']}-delivered.wav"
                    (self.output_dir / relative).write_bytes(
                        pcm_wav(
                            np.frombuffer(audio, dtype="<i2"),
                            utterance["delivered_format"]["sample_rate"],
                        )
                    )
                    utterance["delivered_audio_file"] = relative
            records = self.acoustic_records
            if not records or records[0]["status"] != "delivered":
                report["status"] = "incomplete"
            report["acoustic_clarification"] = {
                "status": records[0]["status"] if records else "not_reached",
                "mode": self.scenario.acoustic_clarification.mode,
                "severity": "hard",
                "utterances": records,
                "user_utterances": self.acoustic_user_utterances,
                "assistant_observations": self.acoustic_assistant_observations,
            }
        (self.output_dir / "events.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return report

    def stop(self, participant_chunk=None, state=None, tool_results=None):
        """Save evidence while the existing pipeline saves its own audio data."""
        self._observe_only(self.controller.now, flush=True)
        self.save_report()
        return super().stop(participant_chunk, state, tool_results)
