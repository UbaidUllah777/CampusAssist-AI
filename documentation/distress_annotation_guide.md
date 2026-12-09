# Distress dataset annotation guide

## Objective

Label each fictional message for whether its text gives the portal a reason to offer personal support. The label describes a routing decision based on the message. It carries no clinical meaning and says nothing about a person's actual emotional state. Emergency controls and advisor routing are separate application responsibilities.

## Apply the labels

| Situation | Decision |
| --- | --- |
| Direct personal support request for coping, emotional strain or safety | Use 1. This includes requests for someone to listen or help the writer through the immediate situation. |
| Indirect support signal | Use 1 when the message conveys inability to cope, substantial disruption to day-to-day functioning, sustained withdrawal, intense fear or a credible personal safety concern. Look for the meaning of the whole message. |
| Ordinary stress and frustration | Use 0 for a complaint, annoyance or ordinary deadline stress when the writer seeks a practical fix and the text gives no further support signal. A practical request and a meaningful support signal can occur together. Use 1 in that case. |
| Ambiguity | Use 0 when only a vague expression or idiom is present and context gives no specific reason to offer support. Use 1 when the surrounding details establish a credible personal signal. Record genuinely unclear cases for review. |
| Negation, quotation or hypothesis | Determine who the words describe and whether they assert a current situation. Negated concerns, fictional dialogue, academic examples and general hypotheticals usually receive 0. A current credible safety concern about another person or a personal request for support can receive 1. |
| Counselling information or personal help | Use 0 for hours, eligibility, locations, accessibility and general booking procedures. Use 1 for a request for human support tied to the writer's experience, coping or safety. |
| Complex administration | Use 0 for requests for advisor help with forms, appeals, deadlines or scheduling that carry no separate support signal. |

## Review and provenance

Start with a scenario, its intended boundary and a rationale. Write distinct renderings that preserve the relevant meaning. Keep every rendering of that scenario in one group. Review each rendering against the guide and adjust or remove it if the rationale no longer fits. Keep stable scenario and query IDs. Store the group rationale, authoring method and review status privately. AI-authored messages use the synthetic origin.

Where reviewers disagree, record both judgments and their rationale privately. Ask a second reviewer to adjudicate with the guide and record the resolution before freezing a human-reviewed revision. Leave a genuinely unresolved item outside a revision prepared for training. This initial snapshot has assistant-assigned labels and awaits independent human review.

Fictional language can reflect authoring habits and underrepresent real ways people ask for help. Lexical checks find some repeated phrasing, and human review is needed to assess meaning and group boundaries. Performance on this corpus would describe a fictional benchmark. Use fictional messages without names, IDs, contact details or actual student records. Keep all row-level material local.
