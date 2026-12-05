# CampusAssist AI user manual

CampusAssist AI has completed training and held-out evaluation for its local CPU intent component. Student-facing chat, verified FAQ answers, distress routing, and support links are planned. The [intent implementation guide](intent_classification.md) describes the developer CLI and required local artifacts.

## Intended student workflow

After the app is implemented, a student will be able to enter a general student affairs question in the chat. Supported answers will include an official source link. When the app cannot identify a verified answer, it will ask for clarification or show an advisor option. Users can choose to follow any support link themselves.

The emergency support control is planned to remain visible before submitting a question and during model failures. The application will use the distress model and keyword rules to suggest a human support route. Chat history will be available for the current session. Students should use general questions and omit student IDs, passwords, payment information or personal records.

Ved will document the actual launch command, required model and FAQ artifacts, supported scenarios, controls, troubleshooting and verified links after the integrated app passes its tests.
