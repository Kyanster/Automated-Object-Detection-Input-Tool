# Automated Object Detection & Input Tool

Automated Object Detection & Input Tool is a Python desktop application built to help with repetitive screen-based review tasks. It watches a selected part of the screen in real time, looks for movement and object activity, and can automatically click the right buttons based on the phase of the workflow. The app includes region selection, template capture for buttons, preview overlays, exclusion zones, and a multi-phase review flow with optional auto-clicking.

## What it does

The tool lets you:
- select a video region to monitor
- select button areas or capture button templates
- detect motion and object activity from on-screen content
- move through a phase-based review process automatically
- use auto-clicking to reduce repeated manual input
- adjust thresholds and masks from the UI while monitoring
- work in smaller windows with a scrollable control panel

The application uses a Tkinter interface for setup and controls, OpenCV for frame analysis and template matching, `mss` for screen capture, and `pyautogui` for automated mouse input.

## Main features

- **Live screen analysis**  
  Captures frames from a selected screen region and analyzes them continuously.

- **Motion and object detection**  
  Uses frame differencing, thresholding, contour analysis, and configurable thresholds to determine movement and object presence.

- **Button template matching**  
  Lets you capture button templates and match them inside a selected button panel before clicking.

- **Auto-click support**  
  Can automatically click matched buttons when auto-click is enabled.

- **Multi-phase workflow**  
  Supports a staged process where the tool monitors, decides, clicks the correct path, and resets for the next cycle.

- **Exclusion zones and masking**  
  Lets you ignore parts of the video region like overlays, progress bars, or controls so they do not interfere with detection.

- **Preview and status logging**  
  Shows a live preview and keeps a status history so you can see what the tool is doing in real time.

## Tech stack

- Python
- Tkinter
- OpenCV
- NumPy
- MSS
- PyAutoGUI

## Requirements

Install the dependencies with:

```bash
pip install opencv-python numpy mss pyautogui
```

Tkinter usually comes with Python on most systems. If it is missing, install the Tk package for your Python environment.

## How to run

```bash
python Automated_Object_Detection_And_Input_Tool.py
```

## Basic setup

1. Open the app.
2. Select the main video region you want the tool to watch.
3. Select the button area or capture the needed button templates.
4. Optionally select play, next, done, or phase-specific button regions depending on the version you are using.
5. Add exclusion zones for anything inside the video frame that should be ignored.
6. Adjust thresholds if needed.
7. Start monitoring.

## Hotkeys

Common hotkeys include:

- `S` = start / stop monitoring
- `Y` = manually click the YES match
- `N` = manually click the NO match
- `P` = manually click the selected play button
- `A` = toggle auto-click on / off
- `Esc` = force stop monitoring

## Notes

- This tool depends heavily on how accurately regions and button templates are captured.
- If a button is not being clicked correctly, re-capturing the template more tightly usually helps.
- Exclusion zones are useful when overlays or progress bars create false movement.
- Thresholds may need to be adjusted depending on video quality, UI layout, and screen scaling.

## Project goal

The goal of this project is to make repetitive visual review tasks faster and more consistent by combining on-screen detection with automated input. Instead of manually watching the same workflow and clicking through each step, the tool handles the repeated parts while still giving the user control over setup, thresholds, and safety.

## Disclaimer

This tool should only be used in environments where automation is allowed and appropriate. Make sure your use follows the rules, policies, and expectations of the platform or workflow you are using it with.
