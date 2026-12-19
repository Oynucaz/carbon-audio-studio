const { app, BrowserWindow, ipcMain, dialog, shell, session } = require("electron");
const path = require("path");
const net = require("net");
const { randomBytes } = require("node:crypto");
const sessionKey = randomBytes(32).toString("hex");
const { spawn, exec } = require("child_process");

const PROJECT_ROOT = path.resolve(__dirname, "..");
const PYTHON_EXE = path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe");

let mainWindow = null;
let pythonProc = null;
let backendPort = 18940;

function findAvailablePort(preferredPort) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.listen(preferredPort, "127.0.0.1", () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
    srv.on("error", () => {
      const srv2 = net.createServer();
      srv2.listen(0, "127.0.0.1", () => {
        const port = srv2.address().port;
        srv2.close(() => resolve(port));
      });
    });
  });
}

function startPythonBackend(port) {
  pythonProc = spawn(
    PYTHON_EXE,
    ["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", String(port)],
    {
      cwd: PROJECT_ROOT,
      windowsHide: true,
      stdio: ["ignore", "inherit", "inherit"],
      env: { ...process.env, CARBON_SESSION_KEY: sessionKey, HF_HUB_OFFLINE: "1" },
    }
  );
  const child = pythonProc;
  child.on("exit", () => {
    if (pythonProc === child) pythonProc = null;
  });
  child.on("error", (err) => {
    console.error("Python motoru baslatilamadi:", err);
  });
}

function stopPythonBackend() {
  if (!pythonProc || !pythonProc.pid) return;
  const pid = pythonProc.pid;
  pythonProc = null;
  if (process.platform === "win32") {
    exec(`taskkill /pid ${pid} /T /F`, () => {});
  } else {
    try {
      process.kill(pid, "SIGTERM");
    } catch (_) {}
  }
}

const gotTheLock = app.requestSingleInstanceLock();
if (!gotTheLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });
}

async function createStudioWindow() {
  backendPort = await findAvailablePort(18940);
  process.env.CARBON_BACKEND_URL = `http://127.0.0.1:${backendPort}`;
  startPythonBackend(backendPort);

  session.defaultSession.setPermissionRequestHandler((contents, permission, callback, details) => {
    callback(Boolean(mainWindow && contents === mainWindow.webContents &&
      permission === "media" && details.mediaTypes?.every(type => type === "audio")));
  });

  mainWindow = new BrowserWindow({
    width: 1460,
    height: 900,
    minWidth: 1120,
    minHeight: 700,
    show: false,
    frame: false,
    backgroundColor: "#090b10",
    title: "Carbon Audio Studio",
    icon: path.join(__dirname, "icon.ico"),
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      additionalArguments: ["--carbon-port=" + backendPort],
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
    },
  });

  mainWindow.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  mainWindow.webContents.on("will-navigate", event => event.preventDefault());
  const studioId = mainWindow.webContents.id;
  const backendOrigin = process.env.CARBON_BACKEND_URL;
  session.defaultSession.webRequest.onBeforeSendHeaders(
    { urls: ["http://127.0.0.1/*"] },
    (details, done) => {
      if (details.webContentsId === studioId && new URL(details.url).origin === backendOrigin &&
          details.method !== "OPTIONS") {
        details.requestHeaders["X-Carbon-Session"] = sessionKey;
      }
      done({ requestHeaders: details.requestHeaders });
    }
  );

  mainWindow.once("ready-to-show", () => {
    mainWindow.show();
    mainWindow.focus();
  });

  await mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"));
  if (mainWindow && !mainWindow.isVisible()) {
    mainWindow.show();
    mainWindow.focus();
  }
}

// IPC Handlers
ipcMain.on("win:minimize", () => mainWindow && mainWindow.minimize());
ipcMain.on("win:maximize", () => {
  if (!mainWindow) return;
  if (mainWindow.isMaximized()) mainWindow.unmaximize();
  else mainWindow.maximize();
});
ipcMain.on("win:close", () => mainWindow && mainWindow.close());

ipcMain.handle("dialog:openMedia", async (_evt, multi = false) => {
  const res = await dialog.showOpenDialog(mainWindow, {
    title: "Ses veya Video Dosyası Seçin",
    properties: multi ? ["openFile", "multiSelections"] : ["openFile"],
    filters: [
      {
        name: "Ses ve Video Dosyaları",
        extensions: ["wav", "mp3", "m4a", "flac", "ogg", "aac", "webm", "mp4", "mkv", "mov", "avi"],
      },
      { name: "Tüm Dosyalar", extensions: ["*"] },
    ],
  });
  return res.canceled ? [] : res.filePaths;
});

ipcMain.handle("dialog:saveMedia", async (_evt, defaultName, fmt) => {
  const filterMap = {
    wav: { name: "24-Bit Stüdyo WAV", extensions: ["wav"] },
    mp3: { name: "320 kbps MP3", extensions: ["mp3"] },
    flac: { name: "Kayıpsız FLAC", extensions: ["flac"] },
    m4a: { name: "AAC M4A", extensions: ["m4a"] },
    mp4: { name: "Temiz Sesli MP4 Video", extensions: ["mp4"] },
  };
  const res = await dialog.showSaveDialog(mainWindow, {
    title: "Temizlenmiş Sesi Dışa Aktar",
    defaultPath: defaultName,
    filters: [filterMap[fmt] || { name: "Medya", extensions: [fmt] }],
  });
  return res.canceled ? null : res.filePath;
});

ipcMain.handle("dialog:pickDir", async () => {
  const res = await dialog.showOpenDialog(mainWindow, {
    title: "Çıktı Klasörünü Seçin",
    properties: ["openDirectory", "createDirectory"],
  });
  return res.canceled || res.filePaths.length === 0 ? null : res.filePaths[0];
});

ipcMain.on("shell:showItem", (_evt, fullPath) => {
  if (fullPath) shell.showItemInFolder(fullPath);
});

if (gotTheLock) {
  app.whenReady().then(createStudioWindow);
}

app.on("before-quit", () => {
  stopPythonBackend();
});

app.on("window-all-closed", () => {
  stopPythonBackend();
  app.quit();
});
