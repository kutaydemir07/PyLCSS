<!--
Copyright (c) 2026 Kutay Demir.
Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
-->

# PyLCSS 4.0.0

PyLCSS (Low-Code System Solutions) is a desktop program for engineering design,
simulation and optimization. It has two parts, CAE and MDAO, which you can
install together or separately. Both work on the same project.

**CAE** builds or imports parts and runs structural, thermal, modal, crash and
flow (CFD) analyses with CalculiX, OpenCourant and OpenFOAM. It also optimizes
shape, size and topology, and generates lattices for additive manufacturing.
**Generative design** compares materials and manufacturing methods for a common
set of loads. Minimize mass under stress and displacement limits or maximize
stiffness at specified masses. CalculiX checks the CAD body of every design. The
results show which load case governs each limit.

**MDAO** connects design variables and functions into a system model drawn as a
block diagram. With that model it computes solution spaces, runs single- and
multi-objective optimization, analyzes the sensitivity to each variable and
trains surrogate models. A CAE study can be one of the functions.

## Generative design

Select **CAE** and **CalculiX** in setup. If CalculiX is already installed,
set its path under **Solver programs**. Open the [bell crank](data/cad_environment/generative_design/03_bell_crank.study)
to compare a free-form design, a milled part and a profile cut from plate.
In **Results**, select two to four designs with Ctrl and click **Compare**.
Check the peak stresses and refine the FEA mesh before using a design.
The [guide](pylcss/user_interface/help/pages/generative_design.html) covers
the assumptions, load cases and other examples.

## Installation

### Windows

Download and run [PyLCSS-4.0.0-Setup-x64.exe](PyLCSS-4.0.0-Setup-x64.exe).
Choose CAE, MDAO or both, then start PyLCSS from the Start menu. Setup includes
the Gmsh mesher. CalculiX, OpenCourant, OpenFOAM and FreeCAD are optional
downloads that you can select in setup. With Microsoft MPI, also optional,
OpenFOAM uses several processor cores.

Setup downloads up to 600 MB of Python packages, so it needs an internet
connection. CAE and MDAO together use about 2 GB of disk space.

### Linux

You need a 64-bit Intel or AMD processor and a distribution from 2022 or later,
such as Ubuntu 22.04, Debian 12 or Fedora 36. Download
[PyLCSS-4.0.0-Linux-x86_64.run](PyLCSS-4.0.0-Linux-x86_64.run) and start it in a
terminal, without `sudo`:

```bash
bash ~/Downloads/PyLCSS-4.0.0-Linux-x86_64.run
```

Setup asks for CAE, MDAO or both and for the optional programs, and adds PyLCSS to
the application menu. It downloads up to 700 MB of Python packages. CAE and MDAO
together use about 3 GB of disk space.

### macOS

You need a Mac with Apple silicon (M1 or later) and macOS 13 or later. Download
[PyLCSS-4.0.0-macOS-arm64.run](PyLCSS-4.0.0-macOS-arm64.run) and start it in
Terminal:

```bash
bash ~/Downloads/PyLCSS-4.0.0-macOS-arm64.run
```

Setup adds PyLCSS to the Applications folder in your home folder. Crash studies do
not run on macOS, because OpenCourant has no version for it. This version has not
been tested on a Mac yet.

### Updating and removing on Linux and macOS

Run a newer setup file to update PyLCSS, or the same one to add a part or a solver.
Your projects, settings and solvers stay. To remove PyLCSS, run
`~/.local/opt/PyLCSS/uninstall.sh` on Linux or `~/Library/PyLCSS/uninstall.sh` on
macOS with `sh`.

### From source

You need Python 3.11 or 3.12. Windows 10/11 is the primary platform.

```powershell
git clone https://github.com/kutaydemir07/PyLCSS.git
cd PyLCSS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[mdao,cae]"
python -m pylcss.main
```

Install `.[mdao]` or `.[cae]` to get only one of them.

CAE also needs external programs. This command lists the programs available
for your platform and asks which to install:

```powershell
python scripts/install_solvers.py
```

Add `--only` to install one of them:

| Option | Program | Needed for |
|---|---|---|
| `--only gmsh` | Gmsh | Meshing |
| `--only ccx` | CalculiX | FEA, shape and size optimization, generative design |
| `--only opencourant` | OpenCourant | Crash studies |
| `--only openfoam` | OpenFOAM v2606 | Flow (CFD) studies |
| `--only msmpi` | Microsoft MPI | OpenFOAM on several processor cores (Windows) |
| `--only freecad` | FreeCAD | Parts modeled in FreeCAD |

If Gmsh is already installed, set `PYLCSS_GMSH_EXE` to its path instead. Paths to
CalculiX, OpenCourant and OpenFOAM can be set in CAE, in the main menu under
**Solver programs…**.

## Help

The user guide is inside the program: press F1. The Home page lists finished
examples that you can open and change.

## License

PyLCSS is source-available under the [PolyForm Shield License 1.0.0](LICENSE).
The software it uses keeps its own licenses, listed in [NOTICE](NOTICE).
