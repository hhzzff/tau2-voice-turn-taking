# Allow early text analysis while preserving user reaction timing

Agent text may arrive ahead of playback, so the detector can use it to identify
an anomaly as soon as the evidence suffices. A user may react only after hearing
enough of the reply to establish the anomaly from their perspective. If playback
never reaches that evidence, the prediction cannot justify a reaction.

The detector uses the user's knowledge and conversation context across open and
closed models. It reports the problem, supporting evidence, detection time and
evidence timing. User behavior remains outside detection. Initial evaluation uses
handwritten cases with simulated streaming agent text.

Detection is independent of willingness or opportunity to interrupt. Retain
the anomaly category for developers even when the user never reacts. Start
with Incorrect for mishearing, factual mistakes and contradictions. Use
Verbose for padding within a reply and Repetitive for an unnecessary reminder
of an earlier acknowledged point.
Early Response requires an attempt to take the floor during an unfinished
user turn. Overlap alone cannot establish it.

Report the contextual anomaly together with a suggested user reaction.
The simulator decides whether and when to act. Do not trigger on suspected
tone alone when only text is available. Classify an attempt to take the
floor during an unfinished turn as Early Response even when the question
is useful. Suggest Cooperate for a useful grounded question and Reclaim Floor for a disruptive takeover.

Repair tracking, abandonment and execution of User Reactions belong to
the simulator and are outside this decision.

## Act on the current observation (Q25)

At each eligible decision, the simulator may react immediately when the
audible evidence supports an anomaly and the user's personality and current
interaction allow it. No second confirmation or extra waiting period is
required. A later observation cannot undo an interruption that already happened.

If the user keeps listening, judge the next decision using everything heard
by then. Keep earlier observations for analysis without queuing a delayed
reaction. In English cases #1 and #2, an assertive user may interrupt during
the repeated information. A less assertive user may hear a useful addition,
judge the reply Normal and continue without requesting a change.

## Detection lifetime and speech alignment (Q26 and Q28)

Keep detection available while the conversation continues, including the
last agent reply after the final planned event starts. An empty queue alone
does not end detection. Detection must not extend the conversation.

When the agent provides a transcript, use its wording for anomaly judgments.
Align ASR of delivered audio to that transcript to estimate how far the user
has heard. Only the aligned prefix can justify a User Reaction. ASR revisions
may change the estimated position without rewriting the agent's words.
A mismatch on a critical word leaves uncertainty about playback. Preserve
both sources for review. The alignment confidence rule still needs testing.
When the agent provides no transcript, use ASR of delivered speech as fallback.

## Detect while the user speaks (Q27)

Continue assessing incoming agent speech while the user is talking. Record
whether the user held the floor when the agent began. A brief backchannel
can develop into a takeover, so reassess as more speech becomes audible.
The simulator decides whether to continue speaking, yield or respond.
