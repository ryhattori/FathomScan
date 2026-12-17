; FathomScan's Windows installer (Inno Setup 6). Built by build_installer.py, which passes the version, the commit
; and the staging folder:  ISCC /DAppVersion=1.0.0 /DCommit=d7bbc3b /DStage=<folder> fathomscan.iss
; Per-user install (no administrator rights) into %LOCALAPPDATA%\Programs\FathomScan. The setup copies uv, the wheels
; of FathomScan and DEPTH and the pinned package list, then install_env.ps1 builds the Python environment (online),
; with the camera's PySpin wheel when the user points to it (it cannot be redistributed).
; Silent: FathomScan-Setup-....exe /VERYSILENT [/PYSPIN="<spinnaker_python-...-cp310-...whl>"]

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Commit
  #define Commit "unknown"
#endif
#ifndef Stage
  #define Stage "build\stage"
#endif

[Setup]
AppId={{5C274A2B-E3F7-4C08-8ABC-C26DC4CD2A8C}
AppName=FathomScan
AppVersion={#AppVersion} ({#Commit})
AppVerName=FathomScan {#AppVersion}
AppPublisher=Hattori Lab, University of Florida
AppPublisherURL=https://github.com/ryhattori/FathomScan
DefaultDirName={localappdata}\Programs\FathomScan
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=dist
OutputBaseFilename=FathomScan-Setup-{#AppVersion}-{#Commit}
SetupIconFile=..\fathomscan\assets\fathomscan.ico
UninstallDisplayIcon={app}\fathomscan.ico
UninstallDisplayName=FathomScan
; The programs' dark look (as the update and install windows), in any Windows theme: the windows' background, and
; the mark beside the first and last pages and at the top of the others (installer/make_wizard_images.py)
WizardStyle=modern dark
WizardBackColor=#0d1117
WizardImageFile=wizard\large-100.bmp,wizard\large-125.bmp,wizard\large-150.bmp,wizard\large-200.bmp
WizardSmallImageFile=wizard\small-100.bmp,wizard\small-125.bmp,wizard\small-150.bmp,wizard\small-200.bmp
Compression=lzma2
SolidCompression=yes
CloseApplications=yes
; Off: Windows' RedirectionGuard (on by default since Inno Setup 6.5) is inherited by install_env.ps1, and uv then
; cannot pass the folder link it makes for the downloaded Python ("untrusted mount point", error 448). The guard
; stops junction tricks that raise privileges; this setup runs with the user's own rights only.
RedirectionGuard=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"

[Files]
Source: "{#Stage}\uv.exe"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "{#Stage}\requirements.txt"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "{#Stage}\install.json"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "{#Stage}\*.whl"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "install_env.ps1"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "install_window.ps1"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "..\fathomscan\assets\fathomscan-256.png"; DestDir: "{app}\setup"; DestName: "icon.png"; Flags: ignoreversion
Source: "..\fathomscan\assets\fathomscan.ico"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; wheels of an earlier version, which would otherwise be installed beside this one's
Type: files; Name: "{app}\setup\*.whl"

[Icons]
; AppUserModelID: the id FathomScan's windows have (fathomscan/gui.py), so a pin to the taskbar is this shortcut
Name: "{autoprograms}\FathomScan"; Filename: "{app}\env\Scripts\fathomscan.exe"; IconFilename: "{app}\fathomscan.ico"; Comment: "Whole-slide fluorescence scanning"; AppUserModelID: "HattoriLab.FathomScan"
Name: "{autodesktop}\FathomScan"; Filename: "{app}\env\Scripts\fathomscan.exe"; IconFilename: "{app}\fathomscan.ico"; Tasks: desktopicon; AppUserModelID: "HattoriLab.FathomScan"

[Run]
Filename: "{app}\env\Scripts\fathomscan.exe"; Description: "Start FathomScan"; Flags: nowait postinstall skipifsilent unchecked

[UninstallDelete]
; built during installation, so not in the uninstaller's own list
Type: filesandordirs; Name: "{app}\env"
Type: filesandordirs; Name: "{app}\setup"

[Messages]
FinishedLabel=FathomScan is installed. Start it from the Start menu.%n%nClose SpinView before starting it: only one program at a time can hold the camera. To add PySpin later, run this installer again and point it to the wheel. Uninstalling leaves your scans, settings and calibration in place.

[Code]
var
  EnvFailed: Boolean;
  PySpinPage: TInputFileWizardPage;

{ The PySpin wheel in the Downloads folder (as unzipped from Teledyne FLIR's download), or ''. }
function FoundPySpin: String;
var
  Downloads: String;
  Found: TFindRec;
begin
  Result := '';
  Downloads := ExpandConstant('{%USERPROFILE}\Downloads');
  if FindFirst(Downloads + '\spinnaker_python-*-cp310-*.whl', Found) then
  begin
    Result := Downloads + '\' + Found.Name;
    FindClose(Found);
    Exit;
  end;
  if FindFirst(Downloads + '\spinnaker_python-*-cp310-*', Found) then
  begin
    try
      repeat
        if (Found.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0) and
           FileExists(Downloads + '\' + Found.Name + '\' + Found.Name + '.whl') then
        begin
          Result := Downloads + '\' + Found.Name + '\' + Found.Name + '.whl';
          Exit;
        end;
      until not FindNext(Found);
    finally
      FindClose(Found);
    end;
  end;
end;

procedure InitializeWizard;
var
  Given: String;
begin
  PySpinPage := CreateInputFilePage(wpSelectTasks,
    'The camera (Spinnaker and PySpin)',
    'FathomScan drives the camera through Teledyne FLIR''s Spinnaker, which cannot be included here.',
    'Before scanning, install from the vendors:' + #13#10 +
    '  1. the Spinnaker SDK (Teledyne FLIR); from the same download, the PySpin wheel' + #13#10 +
    '     for Python 3.10 (spinnaker_python-<version>-cp310-cp310-win_amd64.whl, in a zip file);' + #13#10 +
    '  2. Zaber Launcher, whose message router the stage connects through.' + #13#10 +
    'Downloads: teledynevisionsolutions.com/products/spinnaker-sdk and zaber.com/zaber-launcher' + #13#10 + #13#10 +
    'Point to the PySpin wheel to install it into FathomScan, or leave this empty: FathomScan then starts without ' +
    'the camera and can still open, stitch and register earlier scans.');
  PySpinPage.Add('PySpin wheel (optional):', 'PySpin wheel (*.whl)|*.whl|All files|*.*', '.whl');
  Given := ExpandConstant('{param:PYSPIN|}');
  if Given = '' then
    Given := FoundPySpin;
  PySpinPage.Values[0] := Given;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Wheel: String;
begin
  Result := True;
  if CurPageID = PySpinPage.ID then
  begin
    Wheel := Trim(PySpinPage.Values[0]);
    if (Wheel <> '') and not FileExists(Wheel) then
    begin
      MsgBox('No file at' + #13#10 + Wheel, mbError, MB_OK);
      Result := False;
    end
    else if (Wheel <> '') and (Pos('cp310', ExtractFileName(Wheel)) = 0) then
    begin
      MsgBox('This is not the wheel for Python 3.10 (its name should contain cp310):' + #13#10 + ExtractFileName(Wheel), mbError, MB_OK);
      Result := False;
    end;
  end;
end;

{ Setup's exit code: 1 when the environment could not be built (a silent install's caller sees it). }
function GetCustomSetupExitCode: Integer;
begin
  if EnvFailed then
    Result := 1
  else
    Result := 0;
end;

{ The environment is built by install_env.ps1: shown by install_window.ps1 (the updater's look, no console), or, in a
  silent install, run hidden. }
procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  Script, Params, Wheel: String;
begin
  if CurStep = ssPostInstall then
  begin
    WizardForm.StatusLabel.Caption := 'Building FathomScan''s Python environment (downloads about 1 GB)...';
    if WizardSilent then
      Script := 'install_env.ps1'
    else
      Script := 'install_window.ps1';
    Params := '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + ExpandConstant('{app}\setup\') + Script +
              '" -App "' + ExpandConstant('{app}') + '"';
    Wheel := Trim(PySpinPage.Values[0]);
    if (Wheel <> '') and FileExists(Wheel) then
      Params := Params + ' -PySpin "' + Wheel + '"';
    if not Exec('powershell.exe', Params, '', SW_HIDE, ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then
    begin
      EnvFailed := True;
      if WizardSilent then
        SuppressibleMsgBox('FathomScan''s Python environment could not be built (code ' + IntToStr(ResultCode) + ').' + #13#10 + #13#10 +
               'Check the internet connection and run the installer again. The log is' + #13#10 +
               ExpandConstant('{app}\setup\install.log'), mbError, MB_OK, IDOK);
    end;
  end;
end;

{ The last page says so when the environment was not built (the window has said why). }
procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpFinished) and EnvFailed then
  begin
    WizardForm.FinishedHeadingLabel.Caption := 'FathomScan is not installed yet';
    WizardForm.FinishedLabel.Caption := 'Its Python environment could not be built, or the installation was stopped. ' +
      'Check the internet connection and run the installer again.' + #13#10 + #13#10 + 'The log is ' +
      ExpandConstant('{app}\setup\install.log');
    WizardForm.RunList.Visible := False;
  end;
end;
