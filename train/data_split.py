"""Partition SFT records by configured UTC initialization hour."""


def split_by_init_hour(records, train_hours, val_hours):
    train_hours, val_hours = set(train_hours), set(val_hours)
    if train_hours & val_hours:
        raise ValueError("train_hours and val_hours must not overlap")
    train, validation, excluded = [], [], []
    for record in records:
        value = str(record.get("meta", {}).get("init_time", ""))
        try:
            hour = int(value[-2:]) if len(value) >= 2 else -1
        except ValueError:
            hour = -1
        (train if hour in train_hours else validation if hour in val_hours else excluded).append(record)
    if not train:
        raise ValueError("No training records in configured train_hours")
    return train, validation, excluded
