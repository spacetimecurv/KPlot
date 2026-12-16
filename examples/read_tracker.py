"""Read tracker data from file and calculate eccentricity."""

# Built-in libraries.
from pathlib import Path

# Import the horizon finder class.
from kplot.system.tracker import Tracker

# Call the Tracker constructor.
tracker = Tracker('data/tracker', 'bhns', batchtools=False)

# Load the tracker data.
tracker_data = tracker.tracker_data

# Plot the tracker data.
tracker.plot_tracker(
  output_path=Path("."))

# Compute the eccentricity.
tracker.calc_eccentricity(output_path=Path("."))