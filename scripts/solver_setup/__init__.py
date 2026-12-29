# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The parts of ``scripts/install_solvers.py``.

``releases``   what is downloaded: addresses, SHA-256 values, licenses
``downloads``  download a file and check it
``archives``   unpack an archive, replacing the folder only when it is complete
``notices``    the license notice beside each program
``freecad``    the Windows installer of FreeCAD, and where it put the program
``programs``   install one program and find its executables
``paths``      the folders, and the file from which PyLCSS reads the executables

Only the standard library is used, because the script also runs before the packages are installed.
"""
