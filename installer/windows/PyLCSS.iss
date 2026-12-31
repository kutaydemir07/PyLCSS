; Copyright (c) 2026 Kutay Demir.
; Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

#define AppName "PyLCSS"
#ifndef AppVersion
#error Run build_windows_installer.ps1. It reads the version from pyproject.toml.
#endif
#define AppPublisher "Kutay Demir"
#define StagingRoot "..\..\build\windows-installer\staging"
#ifndef PythonArchiveName
#define PythonArchiveName "python-3.12.10-embed-amd64.zip"
#endif
#ifndef OutputBaseFilename
#define OutputBaseFilename "PyLCSS-" + AppVersion + "-Setup-x64"
#endif

[Setup]
AppId={{E4215032-255A-42DE-82F3-7E4ABF3C4D22}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\PyLCSS
DisableDirPage=no
DefaultGroupName=PyLCSS
DisableProgramGroupPage=yes
OutputDir=..\..
OutputBaseFilename={#OutputBaseFilename}
; pip adds these files after setup has copied its own. The components below add
; the packages that only one workspace needs.
ExtraDiskSpaceRequired=650000000
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; PyLCSS is installed for one user. The Python packages, the solvers and their
; settings are written to the application folder after setup, which a shared
; folder such as Program Files does not allow.
PrivilegesRequired=lowest
WizardStyle=modern
SetupIconFile={#StagingRoot}\launcher\PyLCSS.ico
WizardImageFile={#StagingRoot}\launcher\PyLCSS-wizard.png
WizardSmallImageFile={#StagingRoot}\launcher\PyLCSS-wizard-small.png
SetupLogging=yes
; pylcss/main.py holds this mutex. Setup asks to close PyLCSS before it goes on.
AppMutex=PyLCSS-Running
ChangesAssociations=yes
UninstallDisplayIcon={app}\PyLCSS.exe
VersionInfoVersion={#AppVersion}
VersionInfoCompany={#AppPublisher}
VersionInfoDescription=PyLCSS Setup
VersionInfoCopyright=Copyright (c) 2026 Kutay Demir
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
LicenseFile={#StagingRoot}\app\LICENSE
InfoBeforeFile={#StagingRoot}\app\THIRD_PARTY_NOTICES.txt

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Types]
Name: "both"; Description: "PyLCSS MDAO and CAE"
Name: "mdao"; Description: "PyLCSS MDAO only"
Name: "cae"; Description: "PyLCSS CAE only"
Name: "custom"; Description: "Custom installation"; Flags: iscustom

[Components]
Name: "mdao"; Description: "PyLCSS MDAO: system modeling and optimization"; Types: both mdao; ExtraDiskSpaceRequired: 500000000
Name: "cae"; Description: "PyLCSS CAE: CAD, simulation and generative design"; Types: both cae; ExtraDiskSpaceRequired: 1000000000

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "solvers"; Description: "Download solvers for CAE"; GroupDescription: "Optional third-party programs (each has its own license):"; Flags: checkablealone unchecked; Components: cae
Name: "solvers\calculix"; Description: "CalculiX, required for generative design, FEA and shape or size optimization (GPL v2 or later)"; Flags: unchecked; Components: cae
Name: "solvers\opencourant"; Description: "OpenCourant, for crash and impact (AGPL v3 or later)"; Flags: unchecked; Components: cae
Name: "solvers\openfoam"; Description: "OpenFOAM, for flow (CFD) studies (GPL v3 or later, 203 MB)"; Flags: unchecked; Components: cae
Name: "solvers\openfoam\msmpi"; Description: "Microsoft MPI, so that OpenFOAM uses several processor cores (MIT, 8 MB, needs administrator rights)"; Flags: unchecked; Components: cae
Name: "freecad"; Description: "FreeCAD, for drawing parametric parts (LGPL v2.1, 1 GB, has its own installer)"; GroupDescription: "Optional third-party programs (each has its own license):"; Flags: unchecked; Components: cae

[Files]
Source: "{#StagingRoot}\app\*"; DestDir: "{app}\app"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingRoot}\launcher\PyLCSS.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StagingRoot}\runtime\{#PythonArchiveName}"; DestDir: "{tmp}"; Flags: ignoreversion deleteafterinstall
Source: "{#StagingRoot}\runtime\pip.pyz"; DestDir: "{tmp}"; Flags: ignoreversion deleteafterinstall
Source: "provision_install.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "bootstrap-requirements.lock"; DestDir: "{app}\installer"; Flags: ignoreversion

; Remove the program folders of the old version before the new files are copied.
; External solvers and the files of the user stay.
; KeepUserFiles saves what the user stored in these folders before they go.
[InstallDelete]
Type: filesandordirs; Name: "{app}\app\pylcss"
Type: filesandordirs; Name: "{app}\app\data"
Type: filesandordirs; Name: "{app}\app\scripts"
; An update that the launcher has not installed yet could be older than this setup.
Type: filesandordirs; Name: "{app}\update"

[Registry]
Root: HKA; Subkey: "Software\Classes\.pylcss"; ValueType: string; ValueData: "PyLCSS.Project"; Flags: createvalueifdoesntexist; Check: NoDefaultAssociation('.pylcss')
Root: HKA; Subkey: "Software\Classes\.pylcss\OpenWithProgids"; ValueType: string; ValueName: "PyLCSS.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\PyLCSS.Project"; ValueType: string; ValueData: "PyLCSS Project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\PyLCSS.Project\DefaultIcon"; ValueType: string; ValueData: """{app}\PyLCSS.exe"",0"
Root: HKA; Subkey: "Software\Classes\PyLCSS.Project\shell\open\command"; ValueType: string; ValueData: """{app}\PyLCSS.exe"" ""%1"""
Root: HKA; Subkey: "Software\Classes\.study"; ValueType: string; ValueData: "PyLCSS.Study"; Flags: createvalueifdoesntexist; Components: cae; Check: NoDefaultAssociation('.study')
Root: HKA; Subkey: "Software\Classes\.study\OpenWithProgids"; ValueType: string; ValueName: "PyLCSS.Study"; Flags: uninsdeletevalue; Components: cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.Study"; ValueType: string; ValueData: "PyLCSS Study"; Flags: uninsdeletekey; Components: cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.Study\DefaultIcon"; ValueType: string; ValueData: """{app}\PyLCSS.exe"",0"; Components: cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.Study\shell\open\command"; ValueType: string; ValueData: """{app}\PyLCSS.exe"" ""%1"""; Components: cae
Root: HKA; Subkey: "Software\Classes\.caeproj"; ValueType: string; ValueData: "PyLCSS.CAEProject"; Flags: createvalueifdoesntexist; Components: cae; Check: NoDefaultAssociation('.caeproj')
Root: HKA; Subkey: "Software\Classes\.caeproj\OpenWithProgids"; ValueType: string; ValueName: "PyLCSS.CAEProject"; Flags: uninsdeletevalue; Components: cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.CAEProject"; ValueType: string; ValueData: "PyLCSS CAE Project"; Flags: uninsdeletekey; Components: cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.CAEProject\DefaultIcon"; ValueType: string; ValueData: """{app}\PyLCSS.exe"",0"; Components: cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.CAEProject\shell\open\command"; ValueType: string; ValueData: """{app}\PyLCSS.exe"" ""%1"""; Components: cae

; Clear PyLCSS handlers if CAE is deselected during reinstall.
Root: HKA; Subkey: "Software\Classes\.study\OpenWithProgids"; ValueName: "PyLCSS.Study"; Flags: deletevalue dontcreatekey; Components: not cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.Study"; Flags: deletekey dontcreatekey; Components: not cae
Root: HKA; Subkey: "Software\Classes\.caeproj\OpenWithProgids"; ValueName: "PyLCSS.CAEProject"; Flags: deletevalue dontcreatekey; Components: not cae
Root: HKA; Subkey: "Software\Classes\PyLCSS.CAEProject"; Flags: deletekey dontcreatekey; Components: not cae

[Icons]
Name: "{group}\PyLCSS"; Filename: "{app}\PyLCSS.exe"; WorkingDir: "{app}\app"
Name: "{group}\PyLCSS MDAO"; Filename: "{app}\PyLCSS.exe"; Parameters: "--workspace mdao"; WorkingDir: "{app}\app"; Components: mdao
Name: "{group}\PyLCSS CAE"; Filename: "{app}\PyLCSS.exe"; Parameters: "--workspace cae"; WorkingDir: "{app}\app"; Components: cae
Name: "{group}\PyLCSS License"; Filename: "{app}\app\LICENSE.txt"
Name: "{group}\Third-Party Notices"; Filename: "{app}\app\THIRD_PARTY_NOTICES.txt"
Name: "{autodesktop}\PyLCSS"; Filename: "{app}\PyLCSS.exe"; WorkingDir: "{app}\app"; Tasks: desktopicon

[Run]
Filename: "{app}\PyLCSS.exe"; Description: "Launch PyLCSS"; WorkingDir: "{app}\app"; Flags: nowait postinstall skipifsilent; Check: ProvisioningSucceeded

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app\external_solvers"
Type: filesandordirs; Name: "{app}\app\pylcss"
Type: filesandordirs; Name: "{app}\app\scripts"
Type: filesandordirs; Name: "{app}\app\THIRD_PARTY_LICENSES"
Type: filesandordirs; Name: "{app}\install"
Type: filesandordirs; Name: "{app}\update"
; Caches, logs and downloads. Trained models in data_surrogate remain.
Type: filesandordirs; Name: "{localappdata}\PyLCSS\logs"
Type: filesandordirs; Name: "{localappdata}\PyLCSS\models"
Type: filesandordirs; Name: "{localappdata}\PyLCSS\solver_runs"
Type: filesandordirs; Name: "{localappdata}\PyLCSS\updates"
Type: dirifempty; Name: "{localappdata}\PyLCSS"

[Code]
const
  ProvisioningFailedExitCode = 20;

var
  FailedStep: String;
  KeptFilesFolder: String;

{ -- Files that the user stored in the application folder ------------------ }

function WrittenAt(const FileName: String; var Time: Int64): Boolean;
var
  Found: TFindRec;
begin
  Result := FindFirst(FileName, Found);
  if Result then
  begin
    Time := Int64(Found.LastWriteTime.dwHighDateTime) shl 32 +
      Found.LastWriteTime.dwLowDateTime;
    FindClose(Found);
  end;
end;

{ Copy the files of Source that were written after Since. A file that already
  exists in Target is kept, and the copy gets a number in front of its name.
  Returns the number of copied files. }
function CopyNewerFiles(
  const Source: String;
  const Target: String;
  const Since: Int64
): Integer;
var
  Found: TFindRec;
  Written: Int64;
  Copied: String;
  Number: Integer;
begin
  Result := 0;
  if not FindFirst(Source + '\*', Found) then
    exit;
  try
    repeat
      if (Found.Name = '.') or (Found.Name = '..') then
        continue;
      if Found.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0 then
        Result := Result + CopyNewerFiles(
          Source + '\' + Found.Name, Target + '\' + Found.Name, Since)
      else
      begin
        Written := Int64(Found.LastWriteTime.dwHighDateTime) shl 32 +
          Found.LastWriteTime.dwLowDateTime;
        if Written > Since then
        begin
          Copied := Target + '\' + Found.Name;
          Number := 1;
          while FileExists(Copied) do
          begin
            Number := Number + 1;
            Copied := Target + '\' + IntToStr(Number) + ' ' + Found.Name;
          end;
          if not ForceDirectories(Target) or
             not CopyFile(Source + '\' + Found.Name, Copied, True) then
            RaiseException(
              'Could not save ' + Source + '\' + Found.Name + ' in ' + Target +
              '. Setup has not changed the installed version.');
          Result := Result + 1;
        end;
      end;
    until not FindNext(Found);
  finally
    FindClose(Found);
  end;
end;

{ PyLCSS 3.0.0 saved trained models and edited examples in the folders that an
  update replaces. }
procedure KeepUserFiles();
var
  InstalledAt: Int64;
  Folder: String;
begin
  CopyNewerFiles(
    ExpandConstant('{app}\app\pylcss\data_surrogate'),
    ExpandConstant('{localappdata}\PyLCSS\data_surrogate'), 0);

  { Setup writes the receipt last, so a newer file was saved by the user. }
  if WrittenAt(ExpandConstant('{app}\install\installation.json'), InstalledAt) then
  begin
    Folder := ExpandConstant('{userdocs}\PyLCSS\Edited examples ') +
      GetDateTimeString('yyyy-mm-dd hhnnss', '-', '-');
    if CopyNewerFiles(ExpandConstant('{app}\app\data'), Folder, InstalledAt) > 0 then
      KeptFilesFolder := Folder;
  end;
end;

{ -- Setup steps ------------------------------------------------------------ }

function ProvisioningSucceeded(): Boolean;
begin
  Result := FailedStep = '';
end;

{ Setup's own exit code only covers the files that it copies itself. }
function GetCustomSetupExitCode(): Integer;
begin
  if ProvisioningSucceeded() then
    Result := 0
  else
    Result := ProvisioningFailedExitCode;
end;

function UpdateReadyMemo(
  Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String
): String;
begin
  Result := MemoDirInfo + NewLine + NewLine + MemoTypeInfo + NewLine + NewLine +
    MemoComponentsInfo + NewLine + NewLine;
  if MemoTasksInfo <> '' then
    Result := Result + MemoTasksInfo + NewLine + NewLine;
  Result := Result + 'Internet connection:' + NewLine +
    Space + 'Setup downloads up to 600 MB of Python packages.' + NewLine +
    Space + 'This usually takes 10 to 20 minutes.';
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID <> wpFinished then
    exit;
  if not ProvisioningSucceeded() then
  begin
    WizardForm.FinishedHeadingLabel.Caption := 'PyLCSS setup is not complete';
    WizardForm.FinishedLabel.Caption :=
      'This step failed: ' + FailedStep + #13#10#13#10 +
      'PyLCSS cannot start yet. Check the internet connection and the free ' +
      'disk space, then run this setup program again. It continues with the ' +
      'packages that are already downloaded.' + #13#10#13#10 +
      'Details: ' + ExpandConstant('{app}\install\logs');
  end
  else if KeptFilesFolder <> '' then
    WizardForm.FinishedLabel.Caption :=
      Trim(WizardForm.FinishedLabel.Caption) + #13#10#13#10 +
      'The examples that you changed were saved in ' +
      KeptFilesFolder + '.';
  WizardForm.FinishedLabel.AdjustHeight();
  WizardForm.RunList.Top := WizardForm.FinishedLabel.Top +
    WizardForm.FinishedLabel.Height + ScaleY(12);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Extension, ProgId, Current: String;
  I: Integer;
begin
  if CurUninstallStep <> usPostUninstall then
    exit;
  for I := 1 to 3 do
  begin
    if I = 1 then
    begin
      Extension := '.pylcss';
      ProgId := 'PyLCSS.Project';
    end
    else if I = 2 then
    begin
      Extension := '.study';
      ProgId := 'PyLCSS.Study';
    end
    else
    begin
      Extension := '.caeproj';
      ProgId := 'PyLCSS.CAEProject';
    end;
    if RegQueryStringValue(HKCU, 'Software\Classes\' + Extension, '', Current) and
       (Current = ProgId) then
      RegDeleteValue(HKCU, 'Software\Classes\' + Extension, '');
  end;
end;

function NoDefaultAssociation(const Extension: String): Boolean;
begin
  Result := not RegValueExists(HKCR, Extension, '');
end;

function SelectedWorkspaces(): String;
begin
  if WizardIsComponentSelected('mdao') and WizardIsComponentSelected('cae') then
    Result := 'both'
  else if WizardIsComponentSelected('mdao') then
    Result := 'mdao'
  else
    Result := 'cae';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpSelectComponents) and
     not WizardIsComponentSelected('mdao') and
     not WizardIsComponentSelected('cae') then
  begin
    MsgBox('Select MDAO, CAE, or both to continue.', mbInformation, MB_OK);
    Result := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not WizardIsComponentSelected('mdao') and
     not WizardIsComponentSelected('cae') then
    Result := 'Select MDAO, CAE, or both.';
end;

{ Run a program and wait for it. A required step can be repeated, for example
  after a lost connection. }
function RunAndWait(
  const Executable: String;
  const Parameters: String;
  const Description: String;
  const Required: Boolean
): Boolean;
var
  ResultCode: Integer;
  Answer: Integer;
begin
  repeat
    WizardForm.StatusLabel.Caption := Description + '...';
    WizardForm.StatusLabel.Update;
    Result :=
      Exec(Executable, Parameters, ExpandConstant('{app}\app'), SW_HIDE,
        ewWaitUntilTerminated, ResultCode) and (ResultCode = 0);
    if Result then
      exit;

    Log(Description + ' failed with code ' + IntToStr(ResultCode) + '.');
    Answer := IDCANCEL;
    if Required then
      Answer := SuppressibleMsgBox(
        Description + ' failed.' + #13#10#13#10 +
        'Check the internet connection and the free disk space, then choose ' +
        'Retry. PyLCSS cannot start without this step.' + #13#10#13#10 +
        'Details: ' + ExpandConstant('{app}\install\logs'),
        mbError, MB_RETRYCANCEL, IDCANCEL)
    else
      SuppressibleMsgBox(
        Description + ' did not complete. PyLCSS itself is installed. To add ' +
        'the component later, run this setup program again.',
        mbError, MB_OK, IDOK);
  until Answer <> IDRETRY;
end;

function Provision(const Phase: String; const Description: String): Boolean;
begin
  Result := RunAndWait(
    ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    '-NoProfile -ExecutionPolicy Bypass -File "' +
      ExpandConstant('{app}\installer\provision_install.ps1') +
      '" -InstallRoot "' + ExpandConstant('{app}') +
      '" -PythonArchive "' + ExpandConstant('{tmp}\{#PythonArchiveName}') +
      '" -PipZipApp "' + ExpandConstant('{tmp}\pip.pyz') +
      '" -Phase ' + Phase + ' -Workspaces ' + SelectedWorkspaces(),
    Description, True);
  if not Result then
    FailedStep := Description;
end;

procedure InstallSolver(const Task, Solver, Description: String);
begin
  if WizardIsComponentSelected('cae') and WizardIsTaskSelected(Task) then
    RunAndWait(
      ExpandConstant('{app}\runtime\python\python.exe'),
      '"' + ExpandConstant('{app}\app\scripts\install_solvers.py') +
        '" --only ' + Solver,
      Description, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
    KeepUserFiles();
  if CurStep <> ssPostInstall then
    exit;

  if Provision('Runtime', 'Setting up Python') and
     Provision('Bootstrap', 'Installing pip') and
     Provision('Requirements',
       'Installing the Python packages (large download, 10 to 20 minutes)') and
     Provision('Verify', 'Checking the installation') then
  begin
    InstallSolver('solvers\calculix', 'ccx', 'Installing CalculiX');
    InstallSolver('solvers\opencourant', 'opencourant', 'Installing OpenCourant');
    InstallSolver('solvers\openfoam', 'openfoam', 'Installing OpenFOAM');
    InstallSolver('solvers\openfoam\msmpi', 'msmpi', 'Installing Microsoft MPI');
    InstallSolver('freecad', 'freecad', 'Installing FreeCAD');
  end;
end;
