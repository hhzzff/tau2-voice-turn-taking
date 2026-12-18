# τ-voice Simulation

## Language

**Simulation tick**:
A fixed interval of conversation audio time represented by one scheduler step. Its duration is distinct from the time needed to compute that step.
_Avoid_: wall-clock interval

**Simulation time**:
The conversation timeline advanced by completed simulation ticks.

**Frozen simulation time**:
A clock policy in which simulation time waits for the current step's computation to finish, then advances by one tick duration regardless of computation time.

**Tick computation time**:
The elapsed wall-clock time required to complete one simulation step. It is recorded separately from conversation audio time.

**User correction（用户纠错）**:
The user points out a specific mistake the assistant has made and supplies the correct information or asks the assistant to fix it. The user may interrupt or wait for the assistant to finish.
_Avoid_: correction without naming the speaker

**Assistant clarification（助手澄清）**:
The assistant asks the user a targeted question to resolve something it could not hear clearly or interpret unambiguously. The assistant can ask before making any mistake.
_Avoid_: clarification without naming the speaker

**Acoustic clarification task（声学澄清任务）**:
A task that evaluates **Assistant clarification** when selected words in the user's speech are hard to hear. The user simulator knows what it meant to say but is unaware of the degradation, while the evaluator knows which words were affected and how.

**Dynamic user simulation**:
A conversation in which the user's next action and speech can respond to the agent output actually received during that run.

**Controlled audio replay**:
A diagnostic conversation input whose audio sequence is fixed in advance and does not change in response to the current agent's behavior.

**Agent interruption of user**:
An attempt by the agent to take the floor while the user is still speaking. Overlapping audio alone does not establish that the user yielded.

**User interruption of agent**:
An attempt by the user to take the floor while the agent is still speaking. It is distinct from the agent interrupting the user.

**Backchannel**:
A brief listener acknowledgement that does not seek to take the floor. In rejection, “backchannel” means **User backchannel**, and in proactive interaction it means **Assistant backchannel**.

**User backchannel**:
A brief acknowledgement by the user while the assistant is speaking and retains the floor.

**Assistant backchannel**:
A brief acknowledgement by the assistant during the user’s ongoing turn while the user retains the floor.

**Turn-constructional unit (TCU)**:
A word, phrase or clause that can form a complete contribution in context. A speaker may continue with another TCU without pausing.

**Backchannel slot**:
An opportunity for a listener to acknowledge a TCU while the user keeps the floor. A boundary counts once even if it serves several functions or receives several acknowledgements. The final handoff is excluded.

**Responsive backchannel**:
A short acknowledgement at a slot where the user explicitly invites feedback, for example “you know?” before continuing a story.

**Proactive backchannel**:
A short acknowledgement at a slot where the user continues without inviting feedback. Proactive Rate is the fraction of these unprompted slots that receive an acknowledgement. It is undefined when there are no such slots.

**User within-turn pause**:
A temporary silence between parts of the user's unfinished utterance while the user retains the floor.

**User speech cancellation**:
Withdrawal of the user's remaining unheard speech after yielding the floor. Speech already heard by the agent remains part of the conversation.

**Session resumption**:
Continuing an existing conversation after a connection loss using its retained state.

**Session isolation**:
Keeping the inputs, outputs, and errors of each conversation within that conversation, even when another starts before earlier work has finished.

**Current user goal**:
The outcome the user is currently trying to obtain, including the request still awaiting an answer and any misunderstanding that prevents progress. Completing a test event does not imply satisfying this goal.

**Conversation repair**:
A user or assistant response that corrects a consequential misunderstanding or recovers an abandoned request so the conversation can continue toward the user's goal.

## Planned duplex behavior

**Duplex event queue**:
The list of specific user behaviors planned for a conversation. Each entry is one **Duplex event**.

**Duplex event family**:
A category of planned user behaviors, such as **Interruption**, Rejection, Proactive or Turn Taking.

**Duplex event**:
One specific planned user behavior in the **Duplex event queue**. For example, a deliberate pause within an unfinished utterance is one **Duplex event** in the Rejection family.

**Interruption** (打断事件):
The **Duplex event family** covering planned interruptions of the agent. A planned follow-up question during agent speech is one **Duplex event** in this family.

## Agent response anomalies

**User Reaction**:
A user's response to a perceived **Agent response anomaly**. It may involve a **User interruption of agent** even when no **Duplex event** from the **Interruption** family is planned.

**Agent response anomaly**:
A problem in what the agent understands, says, or leaves unanswered, or in when it responds. A user may notice an anomaly without attempting **Conversation repair**.

### Perception and content

**Incorrect**:
A mistake the user can establish from their own knowledge or the conversation. It covers **Mishearing**, **Wrong** and **Contradictory** without requiring the user to infer the cause.

**Mishearing**:
The agent interprets something the user clearly said as something else.

**Wrong**:
The agent makes a demonstrably false claim.

**Missing**:
The agent replies but leaves an explicit user question unanswered.

**Irrelevant**:
The agent clearly departs from the **Current user goal**. Necessary clarification and relevant setup remain part of the goal.

**Contradictory**:
The agent makes a claim incompatible with its own earlier answer.

### Expression

**Verbose**:
The agent uses unnecessarily elaborate wording to express a simple idea. Extra useful details alone do not establish verbosity.

**Repetitive**:
The agent repeats information it has already conveyed.

### Interaction

**Early Response**:
The agent attempts to take the floor before the user has finished their turn. Overlap during a **Backchannel** or other collaborative contribution that leaves the floor with the user does not qualify.

**No Response**:
The user explicitly requests a response and receives none.
