# Final System Folder
This folder contains the fully integrated code for the Human-Guided Autonomous Drone Search System.

## Added missing feature for KR-11: Implemented mission completion summary
- At the end of the mission, the system now outputs whether a mission was successful or not, and writes a review.
- The review includes: flown path, areas the camera covered, every significant event, and the outcome.
  - Successful: the person was found.
  - Unsuccessful: the time limit ran out, the drone returned to launch, or navigation aborted.
  - Ended early: the program stopped before the end (panel closed, Ctrl+C), with the reason.
  - Flown path: drawn in the 3D view while the drone flies, colored by phase. A panel button shows or hides it.
  - Searched areas: every map cell that was in the camera view is marked.
  - Events: operator commands, zones searched, sightings, FOUND and obstacle alerts are listed with their time and where the drone was.
-  The mission summary is available in the terminal, and a new "Mission review" box was added to the operator panel, with an "Open full review" button.
-  When the "Open full review" button is clicked, it leads the user to an HTML page with the simulation map, a replay slider, and the event table.
-  You can open the review on a later run using python mission_review.py --open (reopens the last review).

## Enhanced system definition for KR-02: LKP is now differentiated from the map's center coordinate. 
- Simulation now takes both the center of the generating simulation map, as well as the LKP (to different inputs).
- In the mission setup window: Under "Search Environment", rather than having the user input the LKP here, we now have them enter the map's center coordinate, which is what we use to generate the simulation environment. The LKP input was moved to the "Missing Person and Zones" section, and this is used to determine the placement of the missing person (which is also influenced by the missing person category).
  - Target with categories "child" and "elderly/dementia"  will spawn closer to the LKP than categories "hiker" and "runner".
- Both the map's center coordinate and LKP uses lat/long.
- Users can leave the LKP input blank, and the simulation will assume that the center coordinate is the LKP.
- LKP coordinate must be in the generated map area (based on the center coordinate). Error message for invalid input will be displayed if this is not met.
- After mission setup and when the simulation builds, we can observe a orange marker for the LKP. If the LKP is on a building, water, a bridge, a tree, or any other collision obstacles, the marker will sit on top of it. Though the LKP is on such objects, the person is ensured to never be there, as it is unreasonable.
- LKP information is also placed in the operator control panel, under the START MISSION button. A warning shows when the LKP is in an "unreasonable" sport (e.g., on top of building, water, etc.).

## Other minor changes:
- Minor bug fix for the heatmap. Unlikely tiles are orange and never red. This includes tiles that are far from the LKP for a child or an elderly person, and tiles already searched. --> Before more than 50% of the map showed red for these categories. Red now only means we are sure that the person can't be there (e.g., water, building, excluded zones, etc.).
- Added on/off features for the obstacles (terrain/geographical features) so the probability map is clearly visible.
- Sim map size and random seed removed from the mission setup window, since they were unnecessary for the KRs (both mandatory and optional).
- Overall cleaned up the files, removed unnecessary files, like those used for testing.
