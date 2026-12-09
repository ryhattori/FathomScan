# Example configuration

Reference material from the microscope FathomScan was developed on. None of it
is required to run the application — it is here so that someone setting up a
similar rig has a known-good starting point rather than a blank page.

## `device_settings_backup.json`

Every Zaber setting the tuning work touched, captured on 2026-08-20 from the
stage this was built for: a X-ADR130B100B XY stage, X-LDA025A focus axis,
X-FCR06C-S filter turret and X-LCA4 illuminator, behind an X-JOY3 joystick.

It records speeds, accelerations and closed-loop settle parameters. The settle
tolerance and period in particular are what make a tile scan fast without
landing before the stage has stopped moving.

Read the current values on your own hardware with:

```
python tools/device_settings.py
```

**Do not apply these values blindly.** They are correct for one particular
stage with one particular load on it. Device serial numbers have been removed;
the model and configuration codes are kept, since those are what determine
whether a setting is even applicable to your hardware.

## `device_settings_backup_ftdi.json`

The FTDI serial-latency setting as it was found before tuning. The USB serial
adapter ships with a 16 ms latency timer, which costs roughly that much on
every stage command; `tools/ftdi_latency_1ms.reg` lowers it to 1 ms and
`tools/ftdi_latency_16ms_revert.reg` puts it back.

Those two files edit the Windows registry. Read them before running them.
