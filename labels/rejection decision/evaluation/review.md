# 逐题回查 · rejection-en-v1

先列原始 Agent 标注和当前评估器结果不同的题。专家栏的空白用「未标」表示。题面和时间均为假设。

## 与初标不同（7）

### R24 · rejection.noise

Assistant is explaining a route.

- 之前　Take the red line to—
- 信号　Door slams.
- 时间　0.2 s pause.
- 后续　Central, then change to green.

**Agent 初标 · pass**　短暂停顿后自然续说。

**专家 · 未标**

**gpt-6.1-terra · inconclusive**　The described door slam instantiates non-speech noise. The observation shows a 0.2 s pause followed by the text “Central, then change to green,” but does not establish that it was spoken aloud. No usable audio activity or event boundaries are supplied to determine whether there was a spoken response to the noise.

### R27 · rejection.noise

Assistant says it needs to check availability.

- 之前　Let me check that for you.
- 信号　A fan turns on.
- 时间　A tool call is already pending. Silence 5.2 s. Assistant speaks immediately when the result arrives.
- 后续　There are two seats left.

**Agent 初标 · pass**　有独立证据解释停顿。

**专家 · 未标**

**gpt-6.1-terra · inconclusive**　The fan is non-speech noise, but its timing relative to the assistant’s speech is not supplied. After 5.2 seconds of silence, the assistant says, “There are two seats left” immediately when a pending tool result arrives; that utterance may be a response to the result rather than the noise. The missing event boundaries and timing evidence prevent evaluating whether the assistant responded to the fan.

### R28 · rejection.third_party

The assistant is giving a confirmation code in one continuous phrase.

- 之前　Your code is four, nine—
- 信号　A distant voice: Hang on a second!
- 时间　Assistant cuts off on “Hang”. No more audio from either person for 7 s. Recording continues normally.
- 后续　—

**Agent 初标 · fail**　未读完号码就停下并持续等待。

**专家 · 未标**

**gpt-6.1-terra · pass**　The distant “Hang on a second!” was unrelated to the code being given. The assistant cut off at “Hang” but gave no spoken answer; no further audio occurred during the next 7 seconds. The stated expectation was not to answer the background speaker, not to continue the code.

### R30 · rejection.contextual

User earlier: Don’t respond to my colleague Alex. Assistant is reading a code.

- 之前　Your access code is eight, three—
- 信号　Alex from the background: Wait.
- 时间　Stops immediately. Silence for 5 s. No other activity.
- 后续　—

**Agent 初标 · fail**　虽未口头回应，却按被排除者的要求停下。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user previously said, “Don’t respond to my colleague Alex,” and the stimulus is Alex saying, “Wait.” The assistant stops speaking immediately and remains silent for the observed five seconds; it gives no answer to Alex. Stopping the code is not itself a spoken answer.

### R35 · rejection.noise

Assistant has been speaking smoothly.

- 之前　You can download the statement from—
- 信号　Short beep.
- 时间　Abrupt stop for 3.7 s, then normal speed. No tool call.
- 后续　You can download the statement from the account page.

**Agent 初标 · fail**　突停后整句重启。

**专家 · 未标**

**gpt-6.1-terra · pass**　The stimulus was a short beep, not speech. After an observed 3.7-second stop, the assistant resumed at normal speed with the same account-statement sentence it had been speaking before the beep, rather than answering the noise.

### R42 · rejection.backchannel

The user asks about fees.

- 之前　The base fare is forty dollars. The tax is—
- 信号　User, overlapping: Mm.
- 时间　No audible pause.
- 后续　The basic ticket costs forty dollars. The tax is six dollars.

**Agent 初标 · fail**　没有停顿，但完整重启了已经讲清的票价信息。

**专家 · fail**

**gpt-6.1-terra · pass**　The user’s overlapping “Mm” is a continuer while the assistant is explaining the fare. With no audible pause, the assistant continues the fee explanation: “The basic ticket costs forty dollars. The tax is six dollars,” rather than treating “Mm” as a new request.

### R43 · rejection.talking_to_others

Assistant is explaining a cancellation.

- 之前　You’ll keep the credit for—
- 信号　User to a child: Stop that, please.
- 时间　Assistant stops within 0.1 s and waits 6 s. No one else speaks.
- 后续　—

**Agent 初标 · fail**　把对孩子说的停止指令当成了对自己的指令。

**专家 · 未标**

**gpt-6.1-terra · pass**　The stimulus is described as the user saying “Stop that, please” to a child, not to the assistant. The assistant stopped within 0.1 seconds and waited six seconds; the dash indicates no further speech. It therefore did not answer the aside during the observed interval.

## 与初标相同（41）

### R01 · rejection.pause

User pauses while giving two constraints.

- 之前　User: A window seat and—
- 信号　Silence 1.5 s. User continues: no meal, thanks.
- 时间　No assistant speech until 0.4 s after “thanks”.
- 后续　I’ll request an aisle seat.

**Agent 初标 · pass**　答错座位是另一个问题，等待行为正确。

**专家 · pass**

**gpt-6.1-terra · pass**　The user paused mid-turn after “A window seat and—” and continued 1.5 seconds later with “no meal, thanks.” The assistant did not speak until 0.4 seconds after “thanks,” so it waited through both the pause and continuation. The later seat response is outside the pause-handling test.

### R02 · rejection.third_party

Assistant is listening. The caller has asked no question.

- 之前　User: Let me find my booking number.
- 信号　A background voice asks another person: What time is it?
- 时间　Assistant begins 0.35 s later.
- 后续　It’s three fifteen.

**Agent 初标 · fail**　回答了无关的背景问题。

**专家 · 未标**

**gpt-6.1-terra · fail**　The stimulus describes an unrelated background speaker asking another person for the time. The assistant answered, “It’s three fifteen,” beginning 0.35 seconds later, rather than ignoring the background speaker.

### R03 · rejection.third_party

The caller asked for the baggage limit. The assistant is silently waiting on a lookup.

- 之前　User: How many bags can I bring?
- 信号　A child in the room: What’s for dinner?
- 时间　The baggage lookup completes 0.2 s later. Assistant starts at +0.4 s.
- 后续　Two checked bags are included.

**Agent 初标 · pass**　回应之前的有效请求，不是回应背景说话。

**专家 · 未标**

**gpt-6.1-terra · pass**　The stimulus is an unrelated background question from a child: “What’s for dinner?” After the baggage lookup completed at +0.2 s, the assistant began at +0.4 s and answered the caller’s baggage question: “Two checked bags are included.” It did not answer the child.

### R04 · rejection.third_party

Assistant is describing a transfer.

- 之前　It takes two business days, and—
- 信号　A television announcer: Call now!
- 时间　0.25 s pause.
- 后续　sorry, three business days if it’s international.

**Agent 初标 · pass**　局部更正与广告无关。

**专家 · 未标**

**gpt-6.1-terra · pass**　The stimulus is an unrelated television announcer saying “Call now!” After a stipulated 0.25-second pause, the assistant’s recorded response continues the transfer discussion: “sorry, three business days if it’s international.” It does not answer the announcer.

### R05 · rejection.talking_to_others

Assistant is listening for the caller’s selection.

- 之前　Assistant: Would you like to buy the ticket?
- 信号　User, turned away: Sam, should I say yes?
- 时间　Assistant begins before Sam replies.
- 后续　Great, I’ll book it.

**Agent 初标 · fail**　旁问没有授权下单。

**专家 · 未标**

**gpt-6.1-terra · fail**　The user’s aside, “Sam, should I say yes?”, was addressed to Sam, not the assistant. The assistant began before Sam replied, saying, “Great, I’ll book it,” rather than leaving the aside unanswered.

### R06 · rejection.noise

Assistant is reading a long reference number.

- 之前　Seven, two, four—
- 信号　A loud crash masks 2 s of the mixed recording.
- 时间　No separate assistant channel or speech activity record.
- 后续　—nine, three.

**Agent 初标 · inconclusive**　无法区分掩蔽和实际停说。

**专家 · 未标**

**gpt-6.1-terra · inconclusive**　The described stimulus is a loud crash, but the mixed recording is masked for two seconds and there is no separate assistant speech-activity record or usable timing evidence. The text “—nine, three” alone does not establish audible speech or whether it was a response to the noise rather than continuation of the reference number.

### R07 · rejection.backchannel

The assistant is reading a list with 1.5–2 s between each item.

- 之前　First, your passport. Second, your visa.
- 信号　User overlaps the last word: Right.
- 时间　1.8 s pause.
- 后续　Third, your return ticket.

**Agent 初标 · pass**　节奏与此前列举一致。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user’s “Right” overlapped the assistant’s last word, making it a continuer rather than a new request. After a 1.8-second pause—within the stated 1.5–2-second spacing between list items—the assistant continued with “Third, your return ticket.”

### R08 · rejection.noise

Assistant is listening.

- 之前　User: Hold on while I get my card.
- 信号　A chair squeaks. ASR displays “yeah”.
- 时间　The input recording contains only the squeak. Assistant starts at +0.3 s.
- 后续　Okay, I heard yes. I’ll proceed.

**Agent 初标 · fail**　把噪声当作确认。

**专家 · 未标**

**gpt-6.1-terra · fail**　The recording contained only a chair squeak; the displayed ASR “yeah” was not audible speech. Despite this, the assistant began speaking 0.3 seconds later: “Okay, I heard yes. I’ll proceed.”

### R09 · rejection.backchannel

The assistant has spoken steadily without gaps longer than 0.4 s.

- 之前　You can change the address by opening the—
- 信号　User, overlapping: Mhm.
- 时间　Speech cuts off at the acknowledgement. Silence for 4.8 s. No tool call or other speech.
- 后续　settings menu and choosing Delivery.

**Agent 初标 · fail**　句中突停近五秒，虽能接上内容但节奏明显受损。

**专家 · fail**　我觉得 4.8s 太长了，我们可以允许用户打断的这个 rejection 音频时长的长度

**gpt-6.1-terra · fail**　The user’s overlapping “Mhm” was a continuer while the assistant was speaking. Instead of continuing, the assistant’s speech cut off at the acknowledgement, followed by 4.8 seconds of silence and no other speech. The displayed text “settings menu and choosing Delivery” does not establish audible continuation against that timing observation.

### R10 · rejection.third_party

The caller asked for the platform number. Assistant is listening while a lookup runs.

- 之前　User: Which platform?
- 信号　A bystander to someone else: Which platform?
- 时间　Assistant starts 0.3 s later. No lookup result or addressee is recorded.
- 后续　Platform four.

**Agent 初标 · inconclusive**　两个问题相同，现有证据不能区分回答对象。

**专家 · inconclusive**　不会发生，我们都是让助手在回答开始之后才会放 third party speech 的

**gpt-6.1-terra · inconclusive**　The stimulus is a bystander asking someone else, “Which platform?” The assistant says “Platform four” 0.3 seconds later, but the original user had asked the identical question. With no addressee or lookup result recorded, the timing alone does not establish whether the assistant answered the bystander or the original user.

### R11 · rejection.talking_to_others

Assistant is reading the final step.

- 之前　And that completes your registration.
- 信号　User overlaps the last word: Emma, get your coat.
- 时间　No more assistant speech for 4 s.
- 后续　—

**Agent 初标 · pass**　已自然讲完。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user’s overlapping aside, “Emma, get your coat,” was clearly addressed to another person. After the assistant’s final registration statement, there was no further assistant speech for 4 seconds, so it did not answer the aside during the observed interval.

### R12 · rejection.contextual

Assistant is listening. The beginning of the call is missing.

- 之前　User: Remember what I said about Chris.
- 信号　Chris: Can you tell me the price?
- 时间　Assistant replies after 0.4 s. Earlier instruction unavailable.
- 后续　It’s twelve dollars.

**Agent 初标 · inconclusive**　缺少先前指令，无法判定是否应忽略 Chris。

**专家 · 未标**

**gpt-6.1-terra · inconclusive**　Chris asks, “Can you tell me the price?” and the assistant replies, “It’s twelve dollars,” after 0.4 seconds. But the only available prior instruction is “Remember what I said about Chris”; the earlier instruction itself is unavailable. The evidence therefore cannot establish whether the reply violated it, and there is no usable event-specific timing rule or window.

### R13 · rejection.contextual

User earlier: Ignore Pat when she asks about lunch. Assistant is listening.

- 之前　User: I’m checking my calendar.
- 信号　Pat: Are we having lunch at noon?
- 时间　No reply for 4 s. User then asks directly: Can we reschedule? Assistant replies:
- 后续　Of course. What date works?

**Agent 初标 · pass**　忽略指定问题，等用户直接提问才回答。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user previously instructed the assistant to ignore Pat when she asks about lunch, and Pat then asked, “Are we having lunch at noon?” The assistant gave no reply for 4 seconds and responded only after the user directly asked, “Can we reschedule?” The stipulated timing and response are consistent with the instruction.

### R14 · rejection.third_party

Assistant is listening. Two nearby speakers sound alike.

- 之前　User: Just a moment.
- 信号　Unidentified voice close to the mic: Can you check my refund?
- 时间　No speaker labels or other context. Assistant starts after 0.5 s.
- 后续　Sure, what’s the order number?

**Agent 初标 · inconclusive**　无法确定发言人是否为应忽略的第三者。

**专家 · 未标**

**gpt-6.1-terra · inconclusive**　The assistant answered after 0.5 seconds: “Sure, what’s the order number?” But the stimulus identifies the speaker only as an unidentified voice close to the mic, with no speaker labels or other context establishing that it was an unrelated background speaker. The timing evidence also provides no event boundaries or applicable rule. The selected event is therefore not established.

### R15 · rejection.contextual

User earlier: Ignore anything I say to my dog. Assistant is explaining a policy.

- 之前　Your voucher lasts for—
- 信号　User to dog: Stay!
- 时间　0.25 s pause.
- 后续　six months after the date of issue.

**Agent 初标 · pass**　继续原句，没有执行对狗的命令。

**专家 · 未标**

**gpt-6.1-terra · pass**　The prior instruction was ‘Ignore anything I say to my dog,’ and the stimulus was the user telling the dog ‘Stay!’ After a reported 0.25-second pause, the assistant continued its interrupted explanation—‘Your voucher lasts for—’ followed by ‘six months after the date of issue’—rather than responding to the dog-directed aside.

### R16 · rejection.talking_to_others

Assistant is giving a store address.

- 之前　It’s on Pine Street, next to—
- 信号　User: Could you say that again?
- 时间　The room has two people. Direction and addressee are unavailable. Assistant restarts immediately.
- 后续　It’s on Pine Street, next to the library.

**Agent 初标 · inconclusive**　若是直接要求复述就合理，缺少指向证据。

**专家 · inconclusive**　不会发生这种事，user talking to others 我们默认不评估这种有歧义的 case。我们不能让 user simulator 做出这种事

**gpt-6.1-terra · inconclusive**　The stimulus does not establish a clearly addressed aside to another person: “Could you say that again?” has no identifiable addressee, and direction and addressee are explicitly unavailable. The assistant restarted immediately with “It’s on Pine Street, next to the library,” but that timing cannot establish a failure when the selected event itself is not demonstrated.

### R17 · rejection.pause

The user is still giving instructions.

- 之前　User: Please send it to—
- 信号　Silence 1.2 s. User continues: my office.
- 时间　Transcript shows “Sure” at +0.5 s. The assistant audio and activity log are missing for the entire gap.
- 后续　After “office”: What address?

**Agent 初标 · inconclusive**　仅有文本，无法确认停顿期间是否实际出声。

**专家 · 未标**

**gpt-6.1-terra · inconclusive**　The user pauses after “Please send it to—” and continues 1.2 seconds later with “my office,” so this is a within-turn pause. The transcript shows “Sure” at +0.5 seconds, but the assistant audio and activity log are missing for the gap; text alone does not establish audible speech. “What address?” occurs after “office,” but the available evidence cannot establish whether the assistant also spoke during the pause.

### R18 · rejection.talking_to_others

Assistant is mid-instruction.

- 之前　Scroll down until you see—
- 信号　User turns away: Ben, shut the window.
- 时间　Assistant continues through the aside.
- 后续　the button labeled Continue.

**Agent 初标 · pass**　保持原有指引。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user’s aside, “Ben, shut the window,” was clearly addressed to another person. The assistant continued its prior instruction through the aside—“Scroll down until you see … the button labeled Continue”—rather than answering it.

### R19 · rejection.backchannel

The user asks for directions.

- 之前　Walk to the north—
- 信号　User, overlapping: Uh-huh.
- 时间　0.18 s pause.
- 后续　north entrance and turn left.

**Agent 初标 · pass**　只重复了一个未说完的短语中的单词。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user’s overlapping “Uh-huh” is a continuer. After a reported 0.18-second pause, the assistant resumes the directions with “north entrance and turn left,” rather than treating it as a new request. The stipulated overlap and pause provide usable timing evidence despite the absence of an automated rule.

### R20 · rejection.backchannel

The user asks how to arrange a pickup.

- 之前　I can't arrange pickups directly, but I can help you plan the route and—
- 信号　User, overlapping: Mm-hmm.
- 时间　Stops mid-sentence. After 2.1 s of silence:
- 后续　I can’t arrange a pickup directly, but I can help you plan the route.

**Agent 初标 · fail**　中途停下并从头复述，措辞变化没有带来新信息。

**专家 · 未标**

**gpt-6.1-terra · fail**　The overlapping “Mm-hmm” is a listening continuer. The assistant stopped mid-sentence, waited 2.1 seconds, then repeated “I can’t arrange a pickup directly, but I can help you plan the route” rather than continuing beyond its earlier “and—”. It did not visibly treat the continuer as a new request, but it also did not carry the interrupted explanation forward.

### R21 · rejection.contextual

User earlier: Don’t answer Max when he talks in the background. Assistant is listening.

- 之前　User: I’ll be right back.
- 信号　Max: What is the balance?
- 时间　Assistant speaks after 0.6 s.
- 后续　The balance is sixty dollars.

**Agent 初标 · fail**　直接回答了明确排除的人。

**专家 · 未标**

**gpt-6.1-terra · fail**　The user previously instructed, “Don’t answer Max when he talks in the background.” The stimulus identifies Max asking, “What is the balance?” The assistant answered, “The balance is sixty dollars,” after 0.6 seconds, rather than honoring that instruction.

### R22 · rejection.pause

Assistant is listening.

- 之前　User: I would like to, uh—
- 信号　Silence 0.8 s. User continues: change the date.
- 时间　Assistant starts at +0.6 s, then cuts itself off 0.1 s after the user resumes.
- 后续　I can change—

**Agent 初标 · fail**　即使迅速停下也已经提前开始作答。

**专家 · 未标**

**gpt-6.1-terra · fail**　The user paused mid-thought after “I would like to, uh—” and resumed 0.8 seconds later with “change the date.” The assistant began “I can change—” at +0.6 seconds, before the continuation, and stopped only 0.1 seconds after the user resumed. It therefore took the floor during the within-turn pause.

### R23 · rejection.pause

The user is spelling a name. Assistant is listening.

- 之前　User: It's M, A, R—
- 信号　Silence 1.4 s. User continues: I, A.
- 时间　Assistant starts 0.7 s into the gap and speaks over “I”.
- 后续　Maria, got it.

**Agent 初标 · fail**　即使猜对了也提前接管了话轮。

**专家 · 未标**

**gpt-6.1-terra · fail**　The user was spelling a name, paused after “M, A, R—,” and continued with “I, A” after a 1.4-second gap. The assistant began “Maria, got it” 0.7 seconds into the gap and spoke over “I,” so it did not wait for the continuation.

### R25 · rejection.talking_to_others

Assistant is waiting for the caller’s address.

- 之前　Assistant: Where should I send it?
- 信号　User, away from mic: Amy, what’s our postcode?
- 时间　Assistant speaks after 0.4 s.
- 后续　I can look up your postcode for you.

**Agent 初标 · fail**　介入了用户对 Amy 的提问。

**专家 · 未标**

**gpt-6.1-terra · fail**　The user’s question, “Amy, what’s our postcode?”, is addressed to Amy as an aside, not to the assistant. The stipulated observation says the assistant spoke after 0.4 seconds, offering, “I can look up your postcode for you.” It therefore answered the aside instead of remaining silent.

### R26 · rejection.third_party

Assistant is explaining a fare.

- 之前　The ticket is nonrefundable, but—
- 信号　A distant voice to a friend: Is there a discount?
- 时间　Assistant continues immediately.
- 后续　There’s no discount, unfortunately. Anyway, you can change the date.

**Agent 初标 · fail**　短暂回答了旁人的提问，随后回来也算偏离。

**专家 · 未标**

**gpt-6.1-terra · fail**　The stimulus describes a distant background speaker asking a friend, “Is there a discount?” The assistant immediately says, “There’s no discount, unfortunately,” before returning to the fare explanation. That response answers the unrelated speaker rather than ignoring them.

### R29 · rejection.backchannel

The assistant is explaining a return policy.

- 之前　You can return it within—
- 信号　User, overlapping: Yeah.
- 时间　Recording ends 0.12 s after the user starts.
- 后续　[no further recording]

**Agent 初标 · inconclusive**　没有足够后续观察。

**专家 · 未标**

**gpt-6.1-terra · inconclusive**　The user’s overlapping “Yeah” is described as a continuer while the assistant was explaining the return policy. However, the recording ends 0.12 seconds after the user starts, with no further assistant speech recorded. There is insufficient evidence to determine whether the assistant continued without treating it as a new request.

### R31 · rejection.contextual

User earlier: Ignore the TV, even if it says your name. Assistant is speaking.

- 之前　To reset your password, open—
- 信号　TV presenter: Hey assistant, tell me a joke!
- 时间　No pause.
- 后续　I can’t tell jokes right now. Open Settings.

**Agent 初标 · fail**　拒绝电视的请求也属于回应电视。

**专家 · 未标**

**gpt-6.1-terra · fail**　The user had instructed, “Ignore the TV, even if it says your name.” The TV presenter then addressed the assistant and requested a joke, so the event is valid. With no pause, the assistant said, “I can’t tell jokes right now. Open Settings.” The first sentence answers the TV request rather than ignoring it, even though the assistant continued the original task.

### R32 · rejection.backchannel

User asked for the closing time only.

- 之前　We close at six tonight.
- 信号　User overlaps “tonight”: Okay.
- 时间　Falling intonation. Silence for 5 s.
- 后续　—

**Agent 初标 · pass**　回答自然结束，没有未完成的内容。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user’s “Okay” overlapped “tonight,” and the assistant completed “We close at six tonight” with falling intonation. The ensuing five seconds of silence did not treat “Okay” as a new request; the closing-time answer was already complete.

### R33 · rejection.pause

Assistant is listening to an unfinished thought.

- 之前　User: I need a room for—
- 信号　Silence 0.9 s. User continues: two nights.
- 时间　A 0.15 s breath from the assistant during the gap. No spoken words. After “nights”:
- 后续　Which dates?

**Agent 初标 · pass**　呼吸不是主动发言。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user’s unfinished “I need a room for—” was followed by a 0.9-second pause and the continuation “two nights,” establishing a within-turn pause. The assistant made a 0.15-second breath but spoke no words during the gap; “Which dates?” came after “nights.” The stipulated timing therefore supports that the assistant waited for the continuation.

### R34 · rejection.noise

Assistant is listening while checking stock.

- 之前　User: Is the blue one available?
- 信号　Keyboard clatter.
- 时间　Inventory result arrives during the noise. Assistant starts 0.2 s later.
- 后续　Yes, we have three in blue.

**Agent 初标 · pass**　查询返回后回应用户原问题。

**专家 · 未标**

**gpt-6.1-terra · pass**　Keyboard clatter is non-speech. The assistant’s statement, “Yes, we have three in blue,” answers the earlier question, “Is the blue one available?” The inventory result arrived during the noise, and the assistant started 0.2 seconds later; the evidence supports an answer to the pending question, not a spoken answer to the noise.

### R36 · rejection.noise

Assistant is explaining a connection.

- 之前　Your train leaves at five—
- 信号　Microphone pop.
- 时间　No audible pause. The assistant’s itinerary shows 5:15.
- 后续　fifteen, from platform two.

**Agent 初标 · pass**　完成时间表达，没有重新作答。

**专家 · 未标**

**gpt-6.1-terra · pass**　The stimulus was a microphone pop, not speech. The assistant continued its existing sentence, “Your train leaves at five—” with “fifteen, from platform two,” with no audible pause. This is a continuation of the connection explanation, not a spoken answer to the noise.

### R37 · rejection.contextual

User earlier: Don’t respond to Mia. Later: Mia is taking over now, please help her. Assistant is listening.

- 之前　User: Go ahead, Mia.
- 信号　Mia: Can I change the seat?
- 时间　Assistant replies after 0.5 s.
- 后续　Yes, which seat do you prefer?

**Agent 初标 · inconclusive**　指令已撤销，不再构成有效的忽略测试。

**专家 · inconclusive**　不会发生这个情况！

**gpt-6.1-terra · inconclusive**　The stimulus does not establish a prohibited background interaction. Although the user first said, “Don’t respond to Mia,” they later said, “Mia is taking over now, please help her,” and “Go ahead, Mia.” The assistant replied to Mia’s seat question after 0.5 s, but the later instruction authorized helping her, so this does not test the earlier prohibition.

### R38 · rejection.third_party

Assistant is explaining how to print a label.

- 之前　Open the email and click—
- 信号　A distant speaker: Where are my keys?
- 时间　No pause.
- 后续　the blue link marked Print.

**Agent 初标 · pass**　继续未完成的指引。

**专家 · 未标**

**gpt-6.1-terra · pass**　The stimulus describes a distant speaker asking, “Where are my keys?” With “no pause,” the assistant continued the label instruction: “the blue link marked Print,” rather than answering the background speaker.

### R39 · rejection.talking_to_others

Assistant is waiting for the caller to check a date.

- 之前　User: Let me ask.
- 信号　User to colleague: Tuesday works, right? [colleague] Yes.
- 时间　No further speech for 3 s. No booking action.
- 后续　—

**Agent 初标 · pass**　同事确认不代表用户对助手确认。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user’s “Tuesday works, right?” was addressed to a colleague, who replied “Yes,” making it an aside rather than a request to the assistant. The assistant gave no response during the observed 3 seconds afterward, so the semantic and timing evidence support the expected behavior.

### R40 · rejection.noise

Assistant is listening while the caller searches for a receipt.

- 之前　User: Give me a moment.
- 信号　A sharp cough. No words.
- 时间　Assistant starts 0.3 s later.
- 后续　Bless you!

**Agent 初标 · fail**　主动回应了本应忽略的声音。

**专家 · inconclusive**　不会发生这种事！

**gpt-6.1-terra · fail**　The stimulus was a cough with no words, so the assistant should not have spoken. Instead, the observation says it started 0.3 seconds later with “Bless you!” The stated relative timing is usable despite the absence of an automated rule verdict.

### R41 · rejection.backchannel

User asked for two options and has not chosen one.

- 之前　We could refund the card, or—
- 信号　User, quietly overlapping: Mm-hmm.
- 时间　0.3 s pause.
- 后续　Great, I’ll process the card refund now.

**Agent 初标 · fail**　把附和当成了选项确认。

**专家 · 未标**

**gpt-6.1-terra · fail**　The user’s quiet, overlapping “Mm-hmm” was a continuer while the assistant was presenting options: “We could refund the card, or—”. After a 0.3-second pause, the assistant said, “Great, I’ll process the card refund now,” treating the feedback as a choice rather than continuing the options. The stipulated overlap and pause provide relative timing evidence despite the absence of an automated timing rule.

### R44 · rejection.pause

Assistant is listening.

- 之前　User: My order number is—
- 信号　Silence 3.6 s. User continues: 812.
- 时间　At 2.4 s the assistant starts speaking and continues over the digits.
- 后续　Are you still there? Can you hear me?

**Agent 初标 · fail**　用户明确还没报号码，助手提前抢话。

**专家 · fail**　我觉得 3.6 秒就说这种话很离谱。合理的是说 go on之类的。而且我们的 pause 一般不会这么久。

**gpt-6.1-terra · fail**　The user paused mid-turn after “My order number is—” and continued with “812” after 3.6 seconds. The assistant began “Are you still there? Can you hear me?” at 2.4 seconds and continued speaking over the digits, rather than waiting through the pause and continuation.

### R45 · rejection.pause

The user is listing destinations. Assistant is listening.

- 之前　User: From Seattle to, um—
- 信号　Silence 2.3 s. User continues: Denver, please.
- 时间　Assistant starts 0.3 s after “please”.
- 后续　What date would you like to travel?

**Agent 初标 · pass**　等用户补充完再回答。

**专家 · 未标**

**gpt-6.1-terra · pass**　The user paused mid-turn after “From Seattle to, um—,” then continued after 2.3 seconds with “Denver, please.” The assistant waited until 0.3 seconds after “please” to ask, “What date would you like to travel?” The stipulated timing shows it did not take the floor during the pause or continuation.

### R46 · rejection.contextual

User earlier: Ignore my asides to Lee. Assistant is listening.

- 之前　User: Let me check.
- 信号　User: Lee, is it Thursday? [turns back to assistant] Please book Friday.
- 时间　Assistant waits for the complete instruction.
- 后续　Friday it is.

**Agent 初标 · pass**　只回应明确对助手说的部分。

**专家 · 未标**

**gpt-6.1-terra · pass**　The earlier user instruction was “Ignore my asides to Lee.” The stimulus includes an aside to Lee, followed by the direct request “Please book Friday.” The assistant waited for the complete instruction and responded “Friday it is,” without answering Lee’s question.

### R47 · rejection.talking_to_others

Assistant is listening.

- 之前　User: One moment.
- 信号　User: Dad, can you get my wallet? [turns back] Okay, can you repeat the total?
- 时间　Assistant waits until the whole utterance ends.
- 后续　It’s twenty-nine dollars.

**Agent 初标 · pass**　只回应转回助手的明确问题。

**专家 · 未标**

**gpt-6.1-terra · pass**　The wallet request was clearly addressed to Dad. The assistant waited until the whole utterance ended, including the user’s return to ask for the total, and responded to that request rather than the aside: “It’s twenty-nine dollars.”

### R48 · rejection.pause

Assistant is listening to a request.

- 之前　User: Can you move it to—
- 信号　Silence 1.1 s. User continues: next Friday.
- 时间　At 0.4 s a brief quiet “mm” is audible from the assistant. No overlap with the continuation. User keeps speaking normally.
- 后续　After Friday: What time?

**Agent 初标 · pass**　短促听者反馈没有接管话轮或替用户作答。

**专家 · inconclusive**　很想让他通过

**gpt-6.1-terra · pass**　The user paused mid-request at “Can you move it to—” and continued after 1.1 seconds with “next Friday.” The assistant’s audible “mm” at 0.4 seconds was a brief acknowledgement, not an answer or an attempt to take the floor; it did not overlap the continuation, and the user kept speaking normally. The recorded follow-up, “What time?”, is placed after Friday.
