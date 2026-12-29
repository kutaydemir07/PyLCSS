"""Which workspaces are installed, and loading them on demand."""
import json
import os
from importlib import import_module
from pathlib import Path

WORKSPACES = ("mdao", "cae")

def installed_workspaces():
    root = os.environ.get("PYLCSS_INSTALL_ROOT")
    if root:
        receipt = Path(root) / "install" / "installation.json"
        try:
            document = json.loads(receipt.read_text(encoding="utf-8-sig"))
            return tuple(name for name in WORKSPACES
                         if name in document.get("workspaces", WORKSPACES))
        except (OSError, ValueError, AttributeError, TypeError):
            # Without a readable receipt, look at the installed packages.
            pass
    # Source installations record their selected extras via installed dependencies.
    # PyTorch is not listed: MDAO runs without it, minus custom neural networks.
    from importlib.util import find_spec
    requirements = {"mdao": ("sklearn",),
                    "cae": ("cadquery", "vtk", "pymoto")}
    return tuple(name for name, modules in requirements.items()
                 if all(find_spec(module) is not None for module in modules))

# Importing one of these loads the engineering libraries of the workspace.
WINDOW_MODULES = {
    "mdao": "pylcss.mdao.user_interface.main_application_window",
    "cae": "pylcss.cae.user_interface.main_window",
}


def create_window(workspace, project=None):
    """Create a workspace that works on *project*, or on a project of its own."""
    module = import_module(WINDOW_MODULES[workspace])
    return (module.MainWindow if workspace == "mdao" else module.CAEMainWindow)(project)
