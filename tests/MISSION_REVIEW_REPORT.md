# KR-11 Mission Completion and Review: Test Report

**User story (KR-11):** As a search-and-rescue operator, I want the system to recognize when a mission has ended, whether successfully or unsuccessfully, and allow me to review the drone's trajectory, searched areas, significant events, and outcome, so that I can understand and evaluate how the mission was executed.

**Before:** the mission ended as FOUND / COMPLETE / ABORT and printed a final report and the raw event list in the terminal. With the GUI, a time limit closed everything at once, and the drone's trajectory was never recorded.

## What was implemented
| Part of KR-11 | How |
|---|---|
| Recognise the end | `MissionRecorder.check_end()` fires once, at the step the mission reaches an end state. |
| Successful / unsuccessful | FOUND is **SUCCESSFUL**. Time limit, return to launch and navigation abort are **UNSUCCESSFUL**. A program stopped before the end (panel or window closed, Ctrl+C, error) is **ENDED EARLY**, with the reason. If START was never pressed, it is **NOT STARTED**. |
| Trajectory | One path point every 0.5 s of sim time: time, x, y, altitude and search phase (zone plan / map-guided search / confirming a sighting). A point is also added whenever the phase changes. Distance flown and highest altitude are recorded. Long missions are thinned, not cut. The path is drawn live in the 3D view, coloured by phase, and can be shown or hidden from the panel. |
| Searched areas | `ProbabilityMap.searched` marks every cell that was in the camera view (or under the sensor footprint), and `searched_time` records how long each was in view. The review reports cells, area, the share of the map and the share of the allowed (not excluded) area. |
| Significant events | Each line of mission history is copied into a timeline with its sim time and the drone's position, in 5 categories: operator commands (accepted and rejected), search (zones searched, map cells chosen), detection (sighting, lost, found), obstacle alerts (UNSAFE, CLIMB, UNREACH, RTL, ABORT) and mission (start, order, end). |
| Outcome and review | `build_review()` collects the outcome, reason, times, path, searched cells, zones (searched, excluded, not reached), the detection result (time, distance, estimate and its error), obstacles, operator commands and the timeline. It is written as JSON plus an HTML page. |
| Where the operator sees it | The terminal summary. The operator panel's new **Mission review** box with **Open full review**. The 3D view gets "MISSION END - outcome" and "START" labels and keeps the flown path. With the GUI, the simulation stays open after the end until the operator closes the panel. `python mission_review.py --open` reopens the last review later. |
| Resume | The path, timeline and searched cells are saved with the mission state, so `--resume` continues them. A damaged review part is dropped and never stops a mission from resuming. |

**The HTML review** (`mission_reviews/mission_review_<date>_<time>.html`) works offline. It contains:
- a map of the search area with searched cells (green), excluded cells (red), zones by status and obstacles;
- the flown path coloured by phase, with start, end, true person position, person estimate and most-likely-remaining-cell markers;
- markers for operator, detection and obstacle events (click one to jump to it in the table);
- a **replay slider** that moves the drone along its path and highlights the events up to that time;
- the outcome banner and summary, and a filterable table of all significant events.

## Files changed
| File | Change |
|---|---|
| `mission_review.py` | **New.** `MissionRecorder`, `build_review`, `write_review`, the HTML/SVG review page, text summaries and the command-line viewer. |
| `main.py` | Records the path and events every step. Recognises the end and writes the review. Draws the flown path live. Handles the panel's review and path buttons. The GUI stays open after the end. The time limit is checked inside the loop. The early-end reason is recorded. Adds `--review-dir`. The review is saved with the mission state. |
| `probability_map.py` | `searched` / `searched_time` masks, filled by `observe_camera()` and `observe()`; `searched_summary()`. |
| `mission_state.py` | Optional `review` part in the saved payload (`build`, `build_from`, `autosave`, `BackgroundSaver`). A damaged review part is dropped on load. |
| `operator_panel.py` | New **Mission review** section: a summary box, **Open full review** (enabled at the end) and **Show / hide flown path**. |
| `tests/test_mission_review_kr11.py` | **New.** 30 tests. |
| `README.md`, `.gitignore` | KR-11 section; `mission_reviews/` ignored. |

## Tests: `tests/test_mission_review_kr11.py`
`python -m unittest tests.test_mission_review_kr11 -v`, 30 tests: **29 pass, 1 skipped**. The skipped one is the panel test, which needs Tkinter and a display (none on the test machine).

| Class | Tests | Checks |
|---|---|---|
| `EndOfMissionTests` | 6 | Outcome for each end state. FOUND recognised once. Time limit, abort and return to launch are unsuccessful with their reasons. Stopped early, and never started. The path stops growing after the end. |
| `TrajectoryTests` | 4 | One point per 0.5 s with altitude and phase. Distance and highest altitude. A phase change adds a point at once. A long mission is thinned but still spans start to end. |
| `SearchedAreaTests` | 5 | Camera view marks cells. Cells add up and survive exclude/include. The sensor footprint counts. The summary numbers. The mask round trip. |
| `TimelineTests` | 4 | Categories. Events carry sim time and drone position. Accepted and rejected commands are counted. Detection and obstacle alerts reach the timeline. The timeline is capped. |
| `ReviewOutputTests` | 5 | The review has every part. The JSON and HTML are written and loaded, files are never overwritten, the page needs no internet, and a non-review file is rejected. Terminal and panel text. A review without optional parts. The command-line viewer rebuilds the page. |
| `ResumeTests` | 3 | Path and searched cells survive save and load. Resuming does not duplicate history. A damaged review part is dropped and the mission still loads. Snapshot validation. |
| `PanelReviewTests` | 1 | Review box text and colours; the Open review and flown path buttons (needs Tk). |
| `MissionReviewEndToEndTests` | 2 | `main.py --headless` with the person at (7, -5.5): SUCCESSFUL review file with path, searched cells, a detection event and the END event. Person far away, `--max-time 45` and `AVOID C`: UNSUCCESSFUL, with the most likely remaining cell, end at 45 s, C excluded and 1 accepted command. |

**Full suite:** `python -m unittest discover -s tests` ran 465 tests. 2 failed and 15 were skipped. The 2 failures are the `test_range_sensor` "single tree" safety distance, which also fails on the unchanged Sprint 3 code with the same stand-in simulator, so it is not caused by this change.

## Manual runs (headless)
| Run | Outcome in the review |
|---|---|
| `--person 7 -5.5` | SUCCESSFUL (FOUND): 27.6 s, 48.1 m flown, 71% of the map searched, zones A, B, C searched, D not reached, estimate error 0.15 m. |
| `--person -12 -12 --max-time 60 --command-script "5:AVOID:C,10:INVESTIGATE:D"` | UNSUCCESSFUL (COMPLETE): time limit, most likely remaining cell (-0.5, 0.5), 86% of the allowed area searched, C excluded, 2 commands accepted, 16 events. |
| Killed with `kill -9` at sim t = 16 s, then `--resume` | The flown path restored (32 points, 29.6 m). The final review's path starts at t = 0, and a "Mission resumed" event is in the timeline. |
| Ctrl+C at sim t = 4.9 s | ENDED EARLY (SEARCHING), "stopped with Ctrl+C". |
| GUI code path with a scripted panel | Review shown in the panel at FOUND. The simulation stayed open until the panel closed. The path was hidden (57 segments removed), shown again, and the review opened in the browser. |

## Still to check with real PyBullet
- These results come from a geometric stand-in for PyBullet (the test machine can't install it).
- Re-run `python -m unittest tests.test_mission_review_kr11 -v` with real PyBullet.
- Run one GUI mission and check that:
  - the coloured path appears behind the drone;
  - the **Mission review** box fills in at the end;
  - **Open full review** opens the page in the browser.
