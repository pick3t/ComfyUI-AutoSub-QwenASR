import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
  name: "AutoSub.LocalVideoPicker",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "AutoSubVideoInput") return;

    const origOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;

      const btn = this.addWidget(
        "button",
        "📂 Browse Local Video (No Size Limit)",
        null,
        async () => {
          const prevName = btn.name;
          btn.name = "📂 Opening file dialog...";
          this.setDirtyCanvas(true, true);
          try {
            const resp = await api.fetchApi("/autosub/pick_video", { method: "POST" });
            const data = await resp.json();
            if (data && data.path) {
              const pathWidget = this.widgets?.find((w) => w.name === "custom_video_path");
              if (pathWidget) {
                pathWidget.value = data.path;
                if (pathWidget.callback) {
                  pathWidget.callback(data.path, app.canvas, this);
                }
              }
            } else if (data && data.error) {
              alert("File picker error: " + data.error);
            }
          } catch (err) {
            alert("Failed to open local file picker: " + err);
          } finally {
            btn.name = prevName;
            this.setDirtyCanvas(true, true);
          }
        }
      );
      btn.serialize = false;
      return r;
    };
  },
});
