import yaml


def apply_overrides(cfg, items):
    """--set augment.families=[addc] cons.att=0 lr=3e-5 : modifica il config; i valori sono in sintassi YAML."""
    for it in items or []:
        key, val = it.split("=", 1)
        *path, last = key.split(".")
        obj = cfg
        for p in path:
            obj = getattr(obj, p)
        assert hasattr(obj, last), f"chiave inesistente nel config: {key}"
        v = yaml.safe_load(val)
        if isinstance(v, str):                      # PyYAML legge 3e-5 come stringa
            try:
                v = float(v)
            except ValueError:
                pass
        setattr(obj, last, v)
    return cfg