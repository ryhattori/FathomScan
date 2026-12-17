# The update window of DEPTH and FathomScan. updates.py (launch) copies this, with the program's icon, to a folder of its own and
# runs it once the program has been asked to close (powershell -File, no console window). It waits for the program to
# close, runs the update's commands one after another - each a hidden process whose output goes to a file the window
# reads, so the window never waits on it - and starts the program again. Windows Forms, not the program's own Qt,
# whose files the update may replace. Exit code 0 when the program was updated and started again.
param(
    [Parameter(Mandatory = $true)][string]$Spec,    # spec.json: name, wait_pid, steps [[exe, args...]...], restart, log
    [string]$Snapshot = "",                         # tests: save the window as <Snapshot>-<n>.png at each change of state
    [switch]$NoRestart                              # tests: do not start the program at the end
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$cfg = Get-Content -Raw -Encoding UTF8 $Spec | ConvertFrom-Json
$name = [string]$cfg.name
$here = Split-Path -Parent $Spec
$Log = $(if ($cfg.log) { [string]$cfg.log } else { Join-Path $here "update.log" })
$steps = @($cfg.steps)
"$(Get-Date -Format s)  Updating $name" | Set-Content -Path $Log -Encoding UTF8

# ---- the window (the programs' dark look) -----------------------------------------------------------------------------
$bg = [System.Drawing.Color]::FromArgb(13, 17, 23)
$surface = [System.Drawing.Color]::FromArgb(22, 27, 34)
$border = [System.Drawing.Color]::FromArgb(48, 54, 61)
$text = [System.Drawing.Color]::FromArgb(230, 237, 243)
$dim = [System.Drawing.Color]::FromArgb(139, 148, 158)
$accent = [System.Drawing.Color]::FromArgb(88, 166, 255)
$good = [System.Drawing.Color]::FromArgb(63, 185, 80)
$bad = [System.Drawing.Color]::FromArgb(248, 81, 73)

$W = 600
$form = New-Object System.Windows.Forms.Form
$form.Text = "Updating $name"
$form.Font = New-Object System.Drawing.Font("Segoe UI", 10)
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.StartPosition = "CenterScreen"
$form.BackColor = $bg
$form.ForeColor = $text
$form.ClientSize = New-Object System.Drawing.Size($W, 200)
try {                                                       # a dark title bar, like the window (Windows 10 2004 and later)
    Add-Type -Namespace DepthUpdate -Name Dwm -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("dwmapi.dll")]
public static extern int DwmSetWindowAttribute(System.IntPtr hwnd, int attr, ref int value, int size);
"@
    $form.Add_HandleCreated({ $on = 1; [void][DepthUpdate.Dwm]::DwmSetWindowAttribute($form.Handle, 20, [ref]$on, 4) })
} catch {}
$ico = Join-Path $here "icon.ico"
if (Test-Path $ico) { try { $form.Icon = New-Object System.Drawing.Icon($ico) } catch {} }

$left = 20
$png = Join-Path $here "icon.png"
if (Test-Path $png) {
    $pic = New-Object System.Windows.Forms.PictureBox
    $bytes = [System.IO.File]::ReadAllBytes($png)            # a copy in memory: the file is not held open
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
$title.Text = "Updating $name"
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
$closeButton = New-Button "Close" ($W - 20 - 120)
$closeButton.Enabled = $false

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
$logButton.Add_Click({ Start-Process notepad.exe -ArgumentList ('"' + $Log + '"') })
$closeButton.Add_Click({ $form.Close() })

function Note([string]$line) {
    $line = $line.TrimEnd()
    if (-not $line) { return }
    Add-Content -Path $Log -Value $line -Encoding UTF8
    $logBox.AppendText($line + "`r`n")
}

function Set-Bar([int]$value) {
    # at once: Windows animates a bar's fill towards its value, which lags behind (one more, then back, does not)
    $value = [Math]::Max(0, [Math]::Min(1000, $value))
    if ($value -lt 1000) { $bar.Value = $value + 1; $bar.Value = $value } else { $bar.Value = 1000; $bar.Value = 999; $bar.Value = 1000 }
}

function Describe-Step($cmd) {
    # what a command does, in words (its full text is in the log)
    $all = ($cmd -join " ")
    if ($all -match "--force-reinstall") { return "Making sure every file of the new version is in place" }
    if ($all -match " -m pip ") { return "Downloading and installing the new version" }
    if ($cmd[0] -match "git(\.exe)?$") { return "Getting the new version with git" }
    return [System.IO.Path]::GetFileName([string]$cmd[0])
}

# ---- the steps, driven by a timer so the window stays responsive --------------------------------------------------
$state = @{ Phase = "wait"; Index = -1; Proc = $null; Out = $null; Err = $null; Pos = @{}; Since = Get-Date; Snap = 0; Code = 1 }

function Snap {
    if (-not $Snapshot) { return }
    $form.Refresh()
    $bmp = New-Object System.Drawing.Bitmap($form.Width, $form.Height)
    $form.DrawToBitmap($bmp, (New-Object System.Drawing.Rectangle(0, 0, $form.Width, $form.Height)))
    $state.Snap += 1
    $bmp.Save("$Snapshot-$($state.Snap).png", [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}

function Read-New {
    foreach ($f in @($state.Out, $state.Err)) { if ($f) { Read-File $f } }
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
    foreach ($line in ($chunk.Substring(0, $end + 1) -split "`r?`n|`r")) {
        if ($line.Trim()) {
            Note $line
            $detail.Text = $line.Trim()
        }
    }
}

function Start-Step([int]$i) {
    $cmd = @($steps[$i])
    $state.Index = $i
    $state.Out = Join-Path $here "step$i.out.txt"
    $state.Err = Join-Path $here "step$i.err.txt"
    $state.Pos = @{}
    $stepLabel.Text = "Step $($i + 1) of $($steps.Count): $(Describe-Step $cmd)..."
    $detail.Text = ""
    Note ""
    Note ("> " + ($cmd -join " "))
    # each argument quoted as Windows programs read them (backslashes before a quote doubled, quotes escaped)
    $quoted = @($cmd | Select-Object -Skip 1 | ForEach-Object {
        if ($_ -and $_ -notmatch '[\s"]') { $_ } else { '"' + (($_ -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"' } })
    $env:PYTHONIOENCODING = "utf-8"
    $env:PIP_NO_COLOR = "1"
    $env:PIP_PROGRESS_BAR = "off"
    $opts = @{ FilePath = $cmd[0]; WindowStyle = "Hidden"; PassThru = $true; WorkingDirectory = $here
               RedirectStandardOutput = $state.Out; RedirectStandardError = $state.Err }
    if ($quoted.Count) { $opts.ArgumentList = ($quoted -join " ") }
    $state.Proc = Start-Process @opts
    $null = $state.Proc.Handle                                  # (kept: ExitCode is read from it once it has ended)
    Snap
}

function Finish([bool]$ok, [string]$why = "") {
    $timer.Stop()
    $bar.Style = "Continuous"
    $closeButton.Enabled = $true
    if ($ok) {
        Set-Bar 1000
        $title.Text = "$name is up to date"
        $title.ForeColor = $good
        $stepLabel.Text = $(if ($NoRestart) { "Updated." } else { "Updated. Starting $name..." })
        $detail.Text = ""
        Note "Updated."
        $state.Code = 0
        Snap
        if (-not $NoRestart -and @($cfg.restart).Count -gt 0) {
            $r = @($cfg.restart)
            $rest = @($r | Select-Object -Skip 1 | ForEach-Object { '"' + $_ + '"' })
            try {
                if ($rest.Count) { Start-Process -FilePath $r[0] -ArgumentList $rest -WorkingDirectory $env:USERPROFILE }
                else { Start-Process -FilePath $r[0] -WorkingDirectory $env:USERPROFILE }
            } catch { Note "Could not start ${name}: $_" }
            # closes the window 2.5 s on: the timer is the script's, and the handler stops it by its own handle (a
            # variable of this function is gone by then - "a method on a null-valued expression", 17 Dec 2026)
            $script:closer = New-Object System.Windows.Forms.Timer
            $script:closer.Interval = 2500
            $script:closer.Add_Tick({ param($sender, $e) $sender.Stop(); $form.Close() })
            $script:closer.Start()
        }
    } else {
        $title.Text = "The update did not finish"
        $title.ForeColor = $bad
        $stepLabel.Text = $why
        Note $why
        Show-Details $true
        Snap
    }
}

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 200
$timer.Add_Tick({
    try {
        if ($state.Phase -eq "wait") {
            $alive = $false
            if ($cfg.wait_pid) { $alive = [bool](Get-Process -Id ([int]$cfg.wait_pid) -ErrorAction SilentlyContinue) }
            if (-not $alive) {
                $state.Phase = "run"
                $bar.Style = "Continuous"
                if ($steps.Count -eq 0) { Finish $true; return }
                Start-Step 0
            } elseif (((Get-Date) - $state.Since).TotalSeconds -gt 600) {
                Finish $false "$name is still open, so nothing was changed. Close it and use Updates again."
            }
            return
        }
        Read-New
        $i = $state.Index
        Set-Bar ([int](1000 * ($i + 0.5) / [Math]::Max(1, $steps.Count)))
        if ($state.Proc.HasExited) {
            Read-New
            $code = $state.Proc.ExitCode
            if ($code -ne 0) {
                Finish $false "Step $($i + 1) failed (exit code $code), so $name was not restarted."
                return
            }
            Set-Bar ([int](1000 * ($i + 1) / $steps.Count))
            if ($i + 1 -lt $steps.Count) { Start-Step ($i + 1) } else { Finish $true }
        }
    } catch {
        Finish $false "The update window failed: $_"
    }
})

$stepLabel.Text = "Waiting for $name to close..."
$bar.Style = "Marquee"
$bar.MarqueeAnimationSpeed = 30
$form.Add_Shown({ Snap; $timer.Start() })
$form.Add_FormClosing({
    param($s, $e)
    if ($state.Phase -eq "run" -and $state.Proc -and -not $state.Proc.HasExited) {
        $e.Cancel = $true                                       # not while a step runs: the program would be half updated
        [System.Windows.Forms.MessageBox]::Show($form, "Please wait: the update is still running.", "Updating $name") | Out-Null
    }
})
[void]$form.ShowDialog()
exit $state.Code
