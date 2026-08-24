next (ship-day morning, idle machine first): re-time 20k and 50k
under the dynamic-padding code, then calibrate --arms distilbert at
the pinned 100k (~70 min total). Then ship: single test run (floors,
tfidf-plain, bm25-k11, distilbert-100k), final cost table, Dutch
figure, confusion matrix, README, audit, push, post 3 draft.
Sweep verdict already in: 20k 0.6963 / 50k 0.7598 / 100k 0.7735 vs
tfidf 0.7459 - transformer passes at a fifth of the data; full rung
killed by memory (reported as limitation).
