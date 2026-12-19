using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

static class Program
{
    [STAThread]
    static void Main()
    {
        try
        {
            string rootDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
            string electronExe = Path.Combine(rootDir, "desktop", "node_modules", "electron", "dist", "electron.exe");
            string appDir = Path.Combine(rootDir, "desktop");

            if (!File.Exists(electronExe))
            {
                MessageBox.Show(
                    "Electron motoru bulunamadi:\n" + electronExe,
                    "Carbon Audio Studio",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = electronExe;
            psi.Arguments = "\"" + appDir + "\"";
            psi.WorkingDirectory = rootDir;
            psi.UseShellExecute = false;
            psi.WindowStyle = ProcessWindowStyle.Normal;
            psi.EnvironmentVariables.Remove("ELECTRON_RUN_AS_NODE");

            Process.Start(psi);
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "Baslatma hatasi:\n" + ex.Message,
                "Carbon Audio Studio",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
        }
    }
}
