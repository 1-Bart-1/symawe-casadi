"""The public names of the package `VSM` on the path, to hold one version against another."""

import importlib
import inspect
import pkgutil


def default_of(parameter):
    """A parameter's default as it is printed, a module by its name, None where it has none."""
    if parameter.default is parameter.empty:
        return None
    if inspect.ismodule(parameter.default):
        return f"<module {parameter.default.__name__!r}>"
    return repr(parameter.default)


def parameters_of(function):
    """Name, kind and default of each parameter of a function, None where it has none."""
    try:
        signature = inspect.signature(getattr(function, "py_func", function))
    except (TypeError, ValueError):
        return None
    return [[parameter.name, parameter.kind.name, default_of(parameter)]
            for parameter in signature.parameters.values()]


def members_of(owner):
    """What a class offers under each public name, its bases' included."""
    found = {}
    for name in dir(owner):
        if name.startswith("_") and name != "__init__":
            continue
        member = inspect.getattr_static(owner, name)
        if isinstance(member, (staticmethod, classmethod)):
            found[name] = parameters_of(member.__func__)
        elif isinstance(member, property):
            found[name] = "property"
            if member.fset:
                found[name + ".fset"] = parameters_of(member.fset)
        elif callable(member):
            found[name] = parameters_of(member)
        else:
            found[name] = "value"
    return found


def names_of():
    """By module of `VSM`, each public name that is the package's own: the parameters of a
    function, the members of a class, or that it is a value. A name that a module takes from
    another module of the package counts in a package's `__init__` only."""
    import VSM

    found = {}
    for info in pkgutil.walk_packages(VSM.__path__, "VSM."):
        if not info.module_finder.find_spec(info.name).origin.endswith(".py"):
            continue  # the compiled library lies in the package where it is installed
        module = importlib.import_module(info.name)
        names = found[info.name] = {}
        for name, value in vars(module).items():
            home = getattr(value, "__module__", None) or ""
            if name.startswith("_") or inspect.ismodule(value):
                continue
            if callable(value) and home != module.__name__ and not (
                    info.ispkg and home.startswith("VSM")):
                continue
            if inspect.isclass(value):
                names[name] = {"members": members_of(value)}
            elif callable(value):
                names[name] = parameters_of(value)
            else:
                names[name] = "value"
    return found
