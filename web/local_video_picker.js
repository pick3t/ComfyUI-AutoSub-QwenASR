import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

function shortLabel(pathStr) {
  if (!pathStr || !String(pathStr).trim()) {
    return "📂 Click to Select Video...";
  }
  const s = String(pathStr).trim();
  const name = s.split(/[\\/]/).pop() || s;
  return "📂 " + name;
}

app.registerExtension({
  name: "AutoSub.LocalVideoPicker",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "AutoSubVideoInput") return;

    const origOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;

      const pathWidget = this.widgets?.find((w) => w.name === "video_path");
      if (!pathWidget) return r;

      // Keep pathWidget for serialization, hide its raw text input box cleanly
      pathWidget.computeSize = () => [0, -4];
      pathWidget.draw = () => {};
      pathWidget.hidden = true;

      // Add a single top clickable bar that shows the chosen filename and opens the native picker directly
      const pickerBtn = this.addWidget(
        "button",
        shortLabel(pathWidget.value),
        null,
        async () => {
          const prevLabel = pickerBtn.name;
          pickerBtn.name = "📂 Selecting video...";
          this.setDirtyCanvas(true, true);
          try {
            const resp = await api.fetchApi("/autosub/pick_video", { method: "POST" });
            const data = await resp.json();
            if (data && data.path) {
              pathWidget.value = data.path;
              pickerBtn.name = shortLabel(data.path);
              if (pathWidget.callback) {
                pathWidget.callback(data.path, app.canvas, this);
              }
            } else {
              pickerBtn.name = prevLabel;
              if (data && data.error) {
                alert("File picker error: " + data.error);
              }
            }
          } catch (err) {
            pickerBtn.name = prevLabel;
            alert("Failed to open local file picker: " + err);
          } finally {
            this.setDirtyCanvas(true, true);
          }
        }
      );
      pickerBtn.serialize = false;

      // Move the clickable video bar to the very top of the node
      const idx = this.widgets.indexOf(pickerBtn);
      if (idx > 0) {
        this.widgets.splice(idx, 1);
        this.widgets.unshift(pickerBtn);
      }

      this._autosubPickerBtn = pickerBtn;
      this._autosubPathWidget = pathWidget;
      return r;
    };

    const origOnConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
      if (this._autosubPickerBtn && this._autosubPathWidget) {
        this._autosubPickerBtn.name = shortLabel(this._autosubPathWidget.value);
      }
      return r;
    };
  },
});
