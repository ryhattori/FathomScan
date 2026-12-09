"""FathomScan - multi-channel tile-scan acquisition for whole-slide fluorescence microscopy.

Built for the Zaber Nucleus stage.

Drives the Zaber stage/illuminator/filter turret and a FLIR camera together so
every captured frame is written to disk already tagged with the stage
coordinates and channel it came from.

Copyright (C) 2026 Ryoma Hattori

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
details.

You should have received a copy of the GNU General Public License along with
this program.  If not, see <https://www.gnu.org/licenses/>.
"""

__version__ = "1.0.0"
