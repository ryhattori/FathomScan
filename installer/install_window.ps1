# The window the Windows installer shows while it builds the program's Python environment: the updater's look
# (depth_gui/assets/updater/update.ps1), in place of a console. It runs install_env.ps1 as a hidden process whose
# output goes to files the window reads, so the window never waits on it, and shows its steps, how much has been
# downloaded, and the whole output on request. Run by depth.iss / fathomscan.iss (powershell -File, no console).
# Exit code: install_env.ps1's (0 when the program imports), 2 when the user stopped the installation.
param(
    [Parameter(Mandatory = $true)][string]$App,
    [string]$PySpin = "",                           # FathomScan: passed on to install_env.ps1
    [string]$Snapshot = "",                         # tests: save the window as <Snapshot>-<n>.png at each step
    [switch]$KeepOpen                               # tests: do not close on success
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$setup = Join-Path $App "setup"
$cfg = Get-Content -Raw (Join-Path $setup "install.json") | ConvertFrom-Json
$name = [string]$cfg.name
$Log = Join-Path $setup "install.log"
# About how much the packages take once unpacked (MB): the bar's measure while they download and are copied in
$expectMB = $(if ($cfg.unpacked_mb) { [double]$cfg.unpacked_mb } else { 1500.0 })
$cache = Join-Path $env:TEMP "$($name.ToLower())-uv-cache"                  # (install_env.ps1's UV_CACHE_DIR)
$sitePackages = Join-Path $App "env\Lib\site-packages"

# A folder's size, quickly (thousands of files every two seconds)
Add-Type -Namespace DepthInstall -Name Disk -MemberDefinition @"
public static long Size(string dir) {
    long n = 0;
    try {
        foreach (string f in System.IO.Directory.EnumerateFiles(dir, "*", System.IO.SearchOption.AllDirectories)) {
            try { n += new System.IO.FileInfo(f).Length; } catch {}
        }
    } catch {}
    return n;
}
"@

# ---- the window (the programs' dark look, as the update window) ---------------------------------------------------
$bg = [System.Drawing.Color]::FromArgb(13, 17, 23)
$surface = [System.Drawing.Color]::FromArgb(22, 27, 34)
$border = [System.Drawing.Color]::FromArgb(48, 54, 61)
$text = [System.Drawing.Color]::FromArgb(230, 237, 243)
$dim = [System.Drawing.Color]::FromArgb(139, 148, 158)
$good = [System.Drawing.Color]::FromArgb(63, 185, 80)
$bad = [System.Drawing.Color]::FromArgb(248, 81, 73)

$W = 600
$form = New-Object System.Windows.Forms.Form
$form.Text = "Installing $name"
$form.Font = New-Object System.Drawing.Font("Segoe UI", 10)
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.MinimizeBox = $true
$form.StartPosition = "CenterScreen"
$form.TopMost = $false
$form.BackColor = $bg
$form.ForeColor = $text
$form.ClientSize = New-Object System.Drawing.Size($W, 200)
try {                                                       # a dark title bar (Windows 10 2004 and later)
    Add-Type -Namespace DepthInstall -Name Dwm -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("dwmapi.dll")]
public static extern int DwmSetWindowAttribute(System.IntPtr hwnd, int attr, ref int value, int size);
"@
    $form.Add_HandleCreated({ $on = 1; [void][DepthInstall.Dwm]::DwmSetWindowAttribute($form.Handle, 20, [ref]$on, 4) })
} catch {}
$ico = Join-Path $App "$($name.ToLower()).ico"
if (Test-Path $ico) { try { $form.Icon = New-Object System.Drawing.Icon($ico) } catch {} }

$left = 20
$png = Join-Path $setup "icon.png"
if (Test-Path $png) {
    $pic = New-Object System.Windows.Forms.PictureBox
    $bytes = [System.IO.File]::ReadAllBytes($png)
    $ms = New-Object System.IO.MemoryStream(, $bytes)
    $pic.Image = New-Object System.Drawing.Bitmap([System.Drawing.Image]::FromStream($ms))
    $pic.SizeMode = "Zoom"
    $pic.Location = New-Object System.Drawing.Point(20, 18)
    $pic.Size = New-Object System.Drawing.Size(56, 56)
    $form.Controls.Add($pic)
    $left = 92
}
$width = $W - $left - 20

$title = New-Object System.Windows.Forms.Label
$title.Text = "Installing $name"
$title.Font = New-Object System.Drawing.Font("Segoe UI", 14, [System.Drawing.FontStyle]::Bold)
$title.Location = New-Object System.Drawing.Point($left, 16)
$title.Size = New-Object System.Drawing.Size($width, 30)
$form.Controls.Add($title)

$stepLabel = New-Object System.Windows.Forms.Label
$stepLabel.Location = New-Object System.Drawing.Point($left, 50)
$stepLabel.Size = New-Object System.Drawing.Size($width, 22)
$form.Controls.Add($stepLabel)

$bar = New-Object System.Windows.Forms.ProgressBar
$bar.Location = New-Object System.Drawing.Point($left, 78)
$bar.Size = New-Object System.Drawing.Size($width, 14)
$bar.Maximum = 1000
$form.Controls.Add($bar)

$detail = New-Object System.Windows.Forms.Label
$detail.Location = New-Object System.Drawing.Point($left, 98)
$detail.Size = New-Object System.Drawing.Size($width, 40)
$detail.ForeColor = $dim
$detail.Font = New-Object System.Drawing.Font("Segoe UI", 9)
$detail.AutoEllipsis = $true
$form.Controls.Add($detail)

function New-Button([string]$label, [int]$x) {
    $b = New-Object System.Windows.Forms.Button
    $b.Text = $label
    $b.Location = New-Object System.Drawing.Point($x, 152)
    $b.Size = New-Object System.Drawing.Size(120, 30)
    $b.FlatStyle = "Flat"
    $b.FlatAppearance.BorderColor = $border
    $b.BackColor = $surface
    $b.ForeColor = $text
    $form.Controls.Add($b)
    return $b
}
$detailsButton = New-Button "Show details" $left
$logButton = New-Button "Open log" ($left + 128)
$closeButton = New-Button "Stop" ($W - 20 - 120)

$logBox = New-Object System.Windows.Forms.TextBox
$logBox.Multiline = $true
$logBox.ReadOnly = $true
$logBox.ScrollBars = "Vertical"
$logBox.WordWrap = $false
$logBox.Font = New-Object System.Drawing.Font("Consolas", 9)
$logBox.BackColor = $surface
$logBox.ForeColor = $text
$logBox.BorderStyle = "FixedSingle"
$logBox.Location = New-Object System.Drawing.Point(16, 198)
$logBox.Size = New-Object System.Drawing.Size(($W - 32), 220)
$logBox.Visible = $false
$form.Controls.Add($logBox)

function Show-Details([bool]$show) {
    $logBox.Visible = $show
    $form.ClientSize = New-Object System.Drawing.Size($W, $(if ($show) { 434 } else { 200 }))
    $detailsButton.Text = $(if ($show) { "Hide details" } else { "Show details" })
}
$detailsButton.Add_Click({ Show-Details (-not $logBox.Visible) })
$logButton.Add_Click({ if (Test-Path $Log) { Start-Process notepad.exe -ArgumentList ('"' + $Log + '"') } })
$closeButton.Add_Click({ $form.Close() })

function Set-Bar([int]$value) {
    # at once: Windows animates a bar's fill towards its value, which lags behind (one more, then back, does not)
    $value = [Math]::Max(0, [Math]::Min(1000, $value))
    if ($value -lt 1000) { $bar.Value = $value + 1; $bar.Value = $value } else { $bar.Value = 1000; $bar.Value = 999; $bar.Value = 1000 }
}

function MB([long]$bytes) {
    if ($bytes -ge 1GB) { return "{0:0.0} GB" -f ($bytes / 1GB) }
    return "{0:0} MB" -f ($bytes / 1MB)
}

# ---- install_env.ps1's steps (its "== " lines), each with its share of the bar and its words here -----------------
$plan = @(
    @{ Key = "^Python ";           Share = 0.06; Say = "Downloading Python" },
    @{ Key = "environment$";       Share = 0.04; Say = "Setting up $name's own Python" },
    @{ Key = "^Packages";          Share = 0.78; Say = "Downloading and installing the packages $name uses" },
    @{ Key = "^$name$";            Share = 0.04; Say = "Installing $name" },
    @{ Key = "^PySpin";            Share = 0.02; Say = "Installing the camera's Python package" },
    @{ Key = "^C\+\+ runtime";     Share = 0.01; Say = "Adding the C++ runtime" },
    @{ Key = "^Check";             Share = 0.03; Say = "Checking that $name starts" },
    @{ Key = "^Parallel loops";    Share = 0.02; Say = "Checking the parallel loops" }
)
if (-not $PySpin) { $plan = @($plan | Where-Object { $_.Key -ne "^PySpin" }) }
$total = 0.0; foreach ($s_ in $plan) { $total += $s_.Share }

$state = @{ Proc = $null; Out = (Join-Path $setup "install_window.out.txt"); Err = (Join-Path $setup "install_window.err.txt")
            Pos = @{}; Step = -1; Done = 0.0; Snap = 0; Code = 1; Over = $false; Tick = 0; Size = 0 }

function Snap {
    if (-not $Snapshot) { return }
    $form.Refresh()
    $bmp = New-Object System.Drawing.Bitmap($form.Width, $form.Height)
    $form.DrawToBitmap($bmp, (New-Object System.Drawing.Rectangle(0, 0, $form.Width, $form.Height)))
    $state.Snap += 1
    $bmp.Save("$Snapshot-$($state.Snap).png", [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}

function On-Line([string]$line) {
    $line = $line.TrimEnd()
    if (-not $line.Trim()) { return }
    $logBox.AppendText($line + "`r`n")
    if ($line -match "^== (.+)$") {
        $what = $Matches[1]
        for ($k = 0; $k -lt $plan.Count; $k++) {
            if ($what -match $plan[$k].Key) {
                if ($state.Step -ge 0) { $state.Done += $plan[$state.Step].Share }
                $state.Step = $k
                $stepLabel.Text = "Step $($k + 1) of $($plan.Count): $($plan[$k].Say)..."
                $detail.Text = ""
                Snap
                break
            }
        }
        return
    }
    if ($line -notmatch "^\*{5,}|^Windows PowerShell transcript|^(Start|End) time|^Username|^RunAs|^Machine|^Host Application|^Process ID|^PS(Version|Edition|Compatible|Remoting)|^(Build|CLR|WSMan|Serialization)Version") {
        $detail.Text = $line.Trim()
    }
}

function Read-File([string]$path) {
    # the output written since the last read, line by line (the last line once complete)
    if (-not (Test-Path $path)) { return }
    if (-not $state.Pos.ContainsKey($path)) { $state.Pos[$path] = 0 }
    $fs = [System.IO.File]::Open($path, "Open", "Read", "ReadWrite")
    try {
        if ($fs.Length -le $state.Pos[$path]) { return }
        $fs.Seek($state.Pos[$path], "Begin") | Out-Null
        $buf = New-Object byte[] ($fs.Length - $state.Pos[$path])
        $n = $fs.Read($buf, 0, $buf.Length)
    } finally { $fs.Close() }
    $chunk = [System.Text.Encoding]::UTF8.GetString($buf, 0, $n)
    $end = $chunk.LastIndexOfAny([char[]]"`r`n")
    if ($end -lt 0) { return }
    $state.Pos[$path] += [System.Text.Encoding]::UTF8.GetByteCount($chunk.Substring(0, $end + 1))
    foreach ($line in ($chunk.Substring(0, $end + 1) -split "`r?`n|`r")) { On-Line $line }
}

function Within-Step {
    # how far into the current step (0-1): the packages by what has arrived on disk, the others half way
    if ($state.Step -lt 0) { return 0.0 }
    if ($plan[$state.Step].Key -ne "^Packages") { return 0.5 }
    $state.Tick += 1
    if ($state.Tick % 10 -eq 1) {                                   # every two seconds
        $got = [DepthInstall.Disk]::Size($cache)
        $placed = [DepthInstall.Disk]::Size($sitePackages)
        $state.Size = 0.7 * [Math]::Min(1.0, $got / ($expectMB * 1MB)) + 0.3 * [Math]::Min(1.0, $placed / ($expectMB * 1MB))
        $detail.Text = $(if ($placed -lt 50MB) { "Downloaded and unpacked so far: $(MB $got)" }
                         else { "Downloaded: $(MB $got); copied into place: $(MB $placed)" })
    }
    return [Math]::Min(0.97, $state.Size)
}

function Finish([bool]$ok, [string]$why = "") {
    $timer.Stop()
    $state.Over = $true
    $closeButton.Text = "Close"
    if ($ok) {
        Set-Bar 1000
        $title.Text = "$name is installed"
        $title.ForeColor = $good
        $stepLabel.Text = "Finishing the setup..."
        $detail.Text = ""
        $state.Code = 0
        Snap
        if (-not $KeepOpen) {
            $script:closer = New-Object System.Windows.Forms.Timer
            $script:closer.Interval = 1500
            $script:closer.Add_Tick({ param($sender, $e) $sender.Stop(); $form.Close() })
            $script:closer.Start()
        }
    } else {
        $title.Text = "$name could not be installed"
        $title.ForeColor = $bad
        $stepLabel.Text = $why
        $logBox.AppendText("`r`n$why`r`n")
        Show-Details $true
        Snap
    }
}

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 200
$timer.Add_Tick({
    try {
        foreach ($f in @($state.Out, $state.Err)) { Read-File $f }
        if ($state.Step -ge 0) { Set-Bar ([int](1000 * ($state.Done + $plan[$state.Step].Share * (Within-Step)) / $total)) }
        if ($state.Proc.HasExited) {
            foreach ($f in @($state.Out, $state.Err)) { Read-File $f }
            $code = $state.Proc.ExitCode
            if ($code -eq 0) { Finish $true }
            else { Finish $false "The installation stopped (exit code $code). Check the internet connection and run the installer again; the log says what failed." }
        }
    } catch {
        Finish $false "The installer's window failed: $_"
    }
})

function Stop-Tree([int]$id) {
    # the installation and every process it started (uv, Python)
    & taskkill.exe /PID $id /T /F 2>&1 | Out-Null
}

$form.Add_Shown({
    Remove-Item -Force $state.Out, $state.Err -ErrorAction SilentlyContinue
    $script_ = Join-Path $setup "install_env.ps1"
    $arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$script_`" -App `"$App`""
    if ($PySpin) { $arguments += " -PySpin `"$PySpin`"" }
    $state.Proc = Start-Process -FilePath "powershell.exe" -ArgumentList $arguments -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $state.Out -RedirectStandardError $state.Err -WorkingDirectory $setup
    $null = $state.Proc.Handle                                  # (kept: ExitCode is read from it once it has ended)
    $stepLabel.Text = "Starting..."
    Snap
    $timer.Start()
})
$form.Add_FormClosing({
    param($s, $e)
    if ($state.Over -or -not $state.Proc -or $state.Proc.HasExited) { return }
    $answer = [System.Windows.Forms.MessageBox]::Show($form, "Stop installing $name? You can run the installer again later.",
        "Installing $name", "YesNo", "Question")
    if ($answer -ne "Yes") { $e.Cancel = $true; return }
    $timer.Stop()
    Stop-Tree $state.Proc.Id
    $state.Code = 2
})
[void]$form.ShowDialog()
exit $state.Code
