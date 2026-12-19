const { contextBridge, ipcRenderer, webUtils } = require("electron");

const port = process.argv.find(arg => /^--carbon-port=\d+$/.test(arg))?.split("=")[1] || "18940";
const backendUrl = "http://127.0.0.1:" + port;

contextBridge.exposeInMainWorld("carbonAPI", {
  getBackendUrl: () => backendUrl,
  minimizeWindow: () => ipcRenderer.send("win:minimize"),
  maximizeWindow: () => ipcRenderer.send("win:maximize"),
  closeWindow: () => ipcRenderer.send("win:close"),
  openMediaDialog: (multi = false) => ipcRenderer.invoke("dialog:openMedia", multi),
  saveMediaDialog: (defaultName, fmt) => ipcRenderer.invoke("dialog:saveMedia", defaultName, fmt),
  pickDirectoryDialog: () => ipcRenderer.invoke("dialog:pickDir"),
  showItemInFolder: (fullPath) => ipcRenderer.send("shell:showItem", fullPath),
  getPathForFile: (file) => {
    try {
      return webUtils && webUtils.getPathForFile ? webUtils.getPathForFile(file) : file.path || "";
    } catch (_) {
      return file.path || "";
    }
  },
});
