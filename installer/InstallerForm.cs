using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace OrionInstaller
{
    public class InstallerForm : Form
    {
        private TextBox dirBox;
        private Button browseBtn;
        private CheckBox chkDesktop;
        private CheckBox chkStartMenu;
        private CheckBox chkVenv;
        private CheckBox chkLaunch;
        private ProgressBar prog;
        private TextBox logBox;
        private Button installBtn;
        private Button closeBtn;

        public InstallerForm()
        {
            Text = "ORION AI — Setup Installer";
            Size = new Size(590, 480);
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            BackColor = Color.FromArgb(7, 17, 30);
            ForeColor = Color.FromArgb(216, 243, 255);
            Font = new Font("Segoe UI", 9.5f);

            try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }

            var titleLbl = new Label
            {
                Text = "O.R.I.O.N. AI — Standalone Setup",
                Font = new Font("Segoe UI Semibold", 14f),
                ForeColor = Color.FromArgb(79, 216, 255),
                Location = new Point(20, 16),
                AutoSize = true
            };
            Controls.Add(titleLbl);

            var subLbl = new Label
            {
                Text = "Installs ORION AI into a dedicated Program folder with Desktop & Start Menu shortcuts.",
                ForeColor = Color.FromArgb(135, 170, 192),
                Location = new Point(22, 46),
                Size = new Size(535, 22)
            };
            Controls.Add(subLbl);

            var dirLbl = new Label
            {
                Text = "Install Directory:",
                Location = new Point(22, 80),
                AutoSize = true
            };
            Controls.Add(dirLbl);

            string defaultDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Programs", "ORION AI"
            );

            dirBox = new TextBox
            {
                Text = defaultDir,
                Location = new Point(22, 102),
                Size = new Size(432, 26),
                BackColor = Color.FromArgb(14, 28, 46),
                ForeColor = Color.White,
                BorderStyle = BorderStyle.FixedSingle
            };
            Controls.Add(dirBox);

            browseBtn = new Button
            {
                Text = "Browse...",
                Location = new Point(462, 101),
                Size = new Size(92, 26),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(18, 42, 68),
                ForeColor = Color.FromArgb(79, 216, 255)
            };
            browseBtn.Click += (s, e) =>
            {
                using (var fbd = new FolderBrowserDialog())
                {
                    fbd.Description = "Select folder to install ORION AI";
                    if (fbd.ShowDialog() == DialogResult.OK)
                        dirBox.Text = Path.Combine(fbd.SelectedPath, "ORION AI");
                }
            };
            Controls.Add(browseBtn);

            chkDesktop = new CheckBox
            {
                Text = "Create Desktop shortcut (ORION AI)",
                Checked = true,
                Location = new Point(24, 140),
                AutoSize = true
            };
            Controls.Add(chkDesktop);

            chkStartMenu = new CheckBox
            {
                Text = "Create Start Menu shortcut",
                Checked = true,
                Location = new Point(295, 140),
                AutoSize = true
            };
            Controls.Add(chkStartMenu);

            chkVenv = new CheckBox
            {
                Text = "Set up Python environment & packages (requires Python 3.10+ & internet)",
                Checked = true,
                Location = new Point(24, 166),
                AutoSize = true
            };
            Controls.Add(chkVenv);

            chkLaunch = new CheckBox
            {
                Text = "Launch ORION AI after installation",
                Checked = true,
                Location = new Point(24, 192),
                AutoSize = true
            };
            Controls.Add(chkLaunch);

            prog = new ProgressBar
            {
                Location = new Point(22, 226),
                Size = new Size(532, 14),
                Minimum = 0,
                Maximum = 100
            };
            Controls.Add(prog);

            logBox = new TextBox
            {
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                Location = new Point(22, 248),
                Size = new Size(532, 136),
                BackColor = Color.FromArgb(4, 10, 20),
                ForeColor = Color.FromArgb(165, 220, 240),
                Font = new Font("Consolas", 8.5f),
                BorderStyle = BorderStyle.FixedSingle
            };
            Controls.Add(logBox);

            installBtn = new Button
            {
                Text = "Install ORION AI",
                Location = new Point(340, 396),
                Size = new Size(128, 32),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(20, 88, 128),
                ForeColor = Color.White
            };
            installBtn.Click += async (s, e) => await RunInstallAsync();
            Controls.Add(installBtn);

            closeBtn = new Button
            {
                Text = "Cancel",
                Location = new Point(476, 396),
                Size = new Size(78, 32),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(22, 32, 46),
                ForeColor = Color.FromArgb(180, 200, 215)
            };
            closeBtn.Click += (s, e) => Close();
            Controls.Add(closeBtn);
        }

        private void Log(string msg)
        {
            if (InvokeRequired) { Invoke(new Action(() => Log(msg))); return; }
            logBox.AppendText(msg + Environment.NewLine);
            logBox.SelectionStart = logBox.Text.Length;
            logBox.ScrollToCaret();
        }

        private void SetProgress(int val)
        {
            if (InvokeRequired) { Invoke(new Action(() => SetProgress(val))); return; }
            prog.Value = Math.Max(0, Math.Min(100, val));
        }

        private static string FindExe(string name)
        {
            var psi = new ProcessStartInfo
            {
                FileName = "where.exe",
                Arguments = name,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true
            };
            try
            {
                using (var p = Process.Start(psi))
                {
                    string output = p.StandardOutput.ReadToEnd();
                    p.WaitForExit(3000);
                    if (p.ExitCode == 0 && !string.IsNullOrWhiteSpace(output))
                    {
                        foreach (var line in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                        {
                            string candidate = line.Trim();
                            if (File.Exists(candidate) && !candidate.ToLowerInvariant().Contains("windowsapps"))
                                return candidate;
                        }
                        return output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)[0].Trim();
                    }
                }
            }
            catch { }
            return null;
        }

        private static int RunCmd(string exe, string args, string workDir, out string combinedOut)
        {
            var psi = new ProcessStartInfo
            {
                FileName = exe,
                Arguments = args,
                WorkingDirectory = workDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using (var p = Process.Start(psi))
            {
                string stdout = p.StandardOutput.ReadToEnd();
                string stderr = p.StandardError.ReadToEnd();
                p.WaitForExit();
                combinedOut = (stdout + "\n" + stderr).Trim();
                return p.ExitCode;
            }
        }

        private static void CreateShortcut(string lnkPath, string targetExe, string args, string workDir, string icoPath)
        {
            string ps = string.Format(
                "$ws = New-Object -ComObject WScript.Shell; " +
                "$sc = $ws.CreateShortcut('{0}'); " +
                "$sc.TargetPath = '{1}'; " +
                "$sc.Arguments = '{2}'; " +
                "$sc.WorkingDirectory = '{3}'; " +
                "$sc.IconLocation = '{4},0'; " +
                "$sc.Description = 'ORION AI — Standalone Native Desktop Assistant'; " +
                "$sc.WindowStyle = 1; $sc.Save()",
                lnkPath.Replace("'", "''"),
                targetExe.Replace("'", "''"),
                args.Replace("'", "''"),
                workDir.Replace("'", "''"),
                icoPath.Replace("'", "''")
            );
            string dummy;
            RunCmd("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -Command \"" + ps.Replace("\"", "\\\"") + "\"", workDir, out dummy);
        }

        private async Task RunInstallAsync()
        {
            string targetDir = dirBox.Text.Trim();
            if (string.IsNullOrEmpty(targetDir))
            {
                MessageBox.Show("Please choose an install directory.", "ORION AI Setup");
                return;
            }

            installBtn.Enabled = false;
            browseBtn.Enabled = false;
            dirBox.Enabled = false;
            closeBtn.Enabled = false;
            bool doDesktop = chkDesktop.Checked;
            bool doStartMenu = chkStartMenu.Checked;
            bool doVenv = chkVenv.Checked;
            bool doLaunch = chkLaunch.Checked;

            try
            {
                await Task.Run(() =>
                {
                    SetProgress(5);
                    Log("Installing ORION AI to: " + targetDir);
                    Directory.CreateDirectory(targetDir);

                    SetProgress(15);
                    Log("Extracting embedded application files...");
                    using (var resStream = Assembly.GetExecutingAssembly().GetManifestResourceStream("orion_app.zip"))
                    {
                        if (resStream == null)
                            throw new Exception("Embedded orion_app.zip payload not found.");
                        using (var zip = new ZipArchive(resStream, ZipArchiveMode.Read))
                        {
                            foreach (var entry in zip.Entries)
                            {
                                string dest = Path.Combine(targetDir, entry.FullName);
                                if (string.IsNullOrEmpty(entry.Name))
                                {
                                    Directory.CreateDirectory(dest);
                                }
                                else
                                {
                                    string parent = Path.GetDirectoryName(dest);
                                    if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);
                                    entry.ExtractToFile(dest, true);
                                }
                            }
                        }
                    }
                    SetProgress(30);
                    Log("Application files installed cleanly.");

                    // Write uninstall.bat
                    string uninst = string.Join("\r\n", new[]
                    {
                        "@echo off",
                        "title Uninstall ORION AI",
                        "echo Removing ORION AI shortcuts and program folder...",
                        "del /q \"%USERPROFILE%\\Desktop\\ORION AI.lnk\" 2>nul",
                        "del /q \"%USERPROFILE%\\OneDrive\\Desktop\\ORION AI.lnk\" 2>nul",
                        "rmdir /s /q \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\ORION AI\" 2>nul",
                        "cd /d \"%TEMP%\"",
                        "rmdir /s /q \"" + targetDir + "\"",
                        "echo ORION AI has been uninstalled.",
                        "pause"
                    });
                    File.WriteAllText(Path.Combine(targetDir, "uninstall.bat"), uninst);

                    string ollamaPath = FindExe("ollama");
                    if (ollamaPath == null)
                        Log("NOTE: Ollama not found. Install from https://ollama.com/download for local LLMs.");
                    else
                        Log("Detected Ollama: " + ollamaPath);

                    string venvPy = Path.Combine(targetDir, "venv", "Scripts", "python.exe");
                    string venvPyw = Path.Combine(targetDir, "venv", "Scripts", "pythonw.exe");

                    if (doVenv)
                    {
                        string pyExe = FindExe("python");
                        if (pyExe == null)
                            throw new Exception("Python 3.10+ is required. Install from https://www.python.org/downloads/ and re-run.");

                        string cmdOut;
                        if (!File.Exists(venvPy))
                        {
                            SetProgress(42);
                            Log("Creating Python virtual environment...");
                            int rc = RunCmd(pyExe, "-m venv venv", targetDir, out cmdOut);
                            if (rc != 0) throw new Exception("Failed to create venv: " + cmdOut);
                        }

                        SetProgress(58);
                        Log("Installing PyTorch (CPU) — please wait...");
                        int rcTorch = RunCmd(venvPy, "-m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu", targetDir, out cmdOut);
                        if (rcTorch != 0) Log("Warning (PyTorch): " + cmdOut);

                        SetProgress(78);
                        Log("Installing ORION AI dependencies (requirements.txt)...");
                        int rcReq = RunCmd(venvPy, "-m pip install --disable-pip-version-check -r requirements.txt", targetDir, out cmdOut);
                        if (rcReq != 0) throw new Exception("Dependency install failed: " + cmdOut);
                        Log("Python environment ready.");
                    }

                    SetProgress(92);
                    string ico = Path.Combine(targetDir, "orion_lyra.ico");
                    string launchExe = File.Exists(venvPyw) ? venvPyw : Path.Combine(targetDir, "run.bat");
                    string launchArgs = File.Exists(venvPyw) ? "\"" + Path.Combine(targetDir, "desktop_app.py") + "\"" : "";

                    if (doDesktop)
                    {
                        string desk = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                        CreateShortcut(Path.Combine(desk, "ORION AI.lnk"), launchExe, launchArgs, targetDir, ico);
                        Log("Created Desktop shortcut.");
                    }
                    if (doStartMenu)
                    {
                        string smDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "ORION AI");
                        Directory.CreateDirectory(smDir);
                        CreateShortcut(Path.Combine(smDir, "ORION AI.lnk"), launchExe, launchArgs, targetDir, ico);
                        Log("Created Start Menu shortcut.");
                    }

                    SetProgress(100);
                    Log("Installation complete!");

                    if (doLaunch)
                    {
                        Log("Launching ORION AI...");
                        Process.Start(new ProcessStartInfo
                        {
                            FileName = launchExe,
                            Arguments = launchArgs,
                            WorkingDirectory = targetDir,
                            UseShellExecute = true
                        });
                    }
                });

                closeBtn.Text = "Finish";
                closeBtn.Enabled = true;
            }
            catch (Exception ex)
            {
                Log("ERROR: " + ex.Message);
                installBtn.Enabled = true;
                browseBtn.Enabled = true;
                dirBox.Enabled = true;
                closeBtn.Enabled = true;
            }
        }

        [STAThread]
        public static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new InstallerForm());
        }
    }
}
