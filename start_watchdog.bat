@echo off
rem Starts the RTD-Net queue watchdog at logon, so a reboot or power cut no
rem longer leaves the GPU idle until someone notices. The watchdog relaunches
rem the queue supervisor, which resumes any interrupted run from its
rem per-epoch *_last.pt. To disable: delete the shortcut
rem "RTD-Net watchdog" from shell:startup.
cd /d E:\RTD-Net
start "" /min E:\conda_envs\kd_yolov8\pythonw.exe -u watchdog.py
