import os
import threading
import time
from datetime import datetime
from tkinter import filedialog

import cv2
import customtkinter as ctk
import pyautogui
import pygetwindow
from PIL import Image
from heatmap import generate_heatmap, overlay_heatmap
from medical_image import load_xray_rgb
import predictions
from predictions import (
    categories_parts,
    get_heatmap_model_and_input,
    predict,
    warm_model_cache,
)

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pynvml
except ImportError:
    pynvml = None

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    DND_FILES = None
    TkinterDnD = None


if TkinterDnD is not None:
    class CTkDnD(ctk.CTk, TkinterDnD.DnDWrapper):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.TkdndVersion = TkinterDnD._require(self)
else:
    class CTkDnD(ctk.CTk):
        pass


# global variables
project_folder = os.path.dirname(os.path.abspath(__file__))
folder_path = os.path.join(project_folder, "images")
results_folder = os.path.join(project_folder, "PredictResults")
RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


class App(CTkDnD):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Bone Fracture Detection")
        self.geometry("980x780")
        self.minsize(720, 720)
        self.configure(fg_color="#0b1118")

        self.is_predicting = False
        self.history = []
        self.current_image_path = None

        self.head_frame = ctk.CTkFrame(master=self, fg_color="#111a24", corner_radius=8)
        self.head_frame.pack(pady=(16, 8), padx=24, fill="x")

        self.main_frame = ctk.CTkFrame(master=self, fg_color="#101820", corner_radius=8)
        self.main_frame.pack(pady=(8, 16), padx=24, fill="both", expand=True)

        self.head_label = ctk.CTkLabel(
            master=self.head_frame,
            text="Bone Fracture Detection",
            font=(ctk.CTkFont("Roboto"), 24, "bold"),
            text_color="#f4f8fb"
        )
        self.head_label.pack(pady=18, padx=16, anchor="nw", side="left")

        info_icon_path = os.path.join(folder_path, "info.png")
        if os.path.exists(info_icon_path):
            img1 = ctk.CTkImage(Image.open(info_icon_path), size=(28, 28))
            self.img_label = ctk.CTkButton(
                master=self.head_frame,
                text="",
                image=img1,
                command=self.open_image_window,
                width=40,
                height=40
            )
            self.img_label.pack(pady=12, padx=12, anchor="ne", side="right")

        self.system_label = ctk.CTkLabel(
            master=self.head_frame,
            text="Checking system status...",
            font=(ctk.CTkFont("Roboto"), 13),
            text_color="#9fb3c8"
        )
        self.system_label.pack(pady=20, padx=12, anchor="e", side="right")

        self.info_label = ctk.CTkLabel(
            master=self.main_frame,
            text="Bone fracture detection system,\nupload an x-ray image for fracture detection.",
            wraplength=420,
            font=(ctk.CTkFont("Roboto"), 16),
            text_color="#d8e3ed"
        )
        self.info_label.pack(pady=(14, 8), padx=10)

        self.upload_btn = ctk.CTkButton(master=self.main_frame, text="Upload Image", command=self.upload_image)
        self.upload_btn.pack(pady=8, padx=1)

        self.image_area = ctk.CTkFrame(master=self.main_frame, fg_color="transparent")
        self.image_area.pack(pady=8, padx=16, fill="x")

        self.frame2 = ctk.CTkFrame(master=self.image_area, fg_color="#0b1118", width=300, height=300, corner_radius=8)
        self.frame2.pack(pady=4, padx=10, side="left", expand=True)
        self.frame2.pack_propagate(False)

        self.heatmap_frame = ctk.CTkFrame(master=self.image_area, fg_color="#0b1118", width=300, height=300, corner_radius=8)
        self.heatmap_frame.pack(pady=4, padx=10, side="left", expand=True)
        self.heatmap_frame.pack_propagate(False)

        self.display_image = ctk.CTkLabel(master=self.frame2, text="", text_color="#9fb3c8")
        self.display_image.pack(pady=10, padx=10, expand=True)

        self.heatmap_image = ctk.CTkLabel(master=self.heatmap_frame, text="Heatmap preview", text_color="#6f8397")
        self.heatmap_image.pack(pady=10, padx=10, expand=True)

        placeholder_path = os.path.join(folder_path, "Question_Mark.jpg")
        if os.path.exists(placeholder_path):
            self._set_label_image(self.display_image, placeholder_path, max_size=(270, 270))

        self.predict_btn = ctk.CTkButton(
            master=self.main_frame,
            text="Predict",
            command=self.predict_gui,
            state="disabled"
        )
        self.predict_btn.pack(pady=8, padx=1)

        self.loading_bar = ctk.CTkProgressBar(master=self.main_frame, mode="indeterminate", width=300)
        self.loading_bar.pack(pady=(2, 6), padx=1)
        self.loading_bar.stop()
        self.loading_bar.set(0)

        self.result_frame = ctk.CTkFrame(master=self.main_frame, fg_color="transparent", width=260, height=120)
        self.result_frame.pack(pady=5, padx=5)

        self.res_label = ctk.CTkLabel(
            master=self.result_frame,
            text="",
            font=(ctk.CTkFont("Roboto"), 22),
            text_color="#f4f8fb"
        )
        self.res_label.pack(pady=4, padx=20)

        self.res2_label = ctk.CTkLabel(
            master=self.result_frame,
            text="",
            font=(ctk.CTkFont("Roboto"), 26, "bold")
        )
        self.res2_label.pack(pady=4, padx=20)

        self.confidence_label = ctk.CTkLabel(
            master=self.result_frame,
            text="Confidence: --",
            font=(ctk.CTkFont("Roboto"), 14),
            text_color="#9fb3c8"
        )
        self.confidence_label.pack(pady=(2, 0), padx=20)

        self.confidence_bar = ctk.CTkProgressBar(master=self.result_frame, width=320)
        self.confidence_bar.pack(pady=(4, 8), padx=20)
        self.confidence_bar.set(0)

        self.save_btn = ctk.CTkButton(master=self.result_frame, text="Save Result", command=self.save_result)
        self.save_label = ctk.CTkLabel(master=self.result_frame, text="")

        self.history_label = ctk.CTkLabel(
            master=self.main_frame,
            text="Prediction History",
            font=(ctk.CTkFont("Roboto"), 15, "bold"),
            text_color="#d8e3ed"
        )
        self.history_label.pack(pady=(8, 2), padx=10)

        self.history_box = ctk.CTkTextbox(master=self.main_frame, height=110, width=760, fg_color="#0b1118")
        self.history_box.pack(pady=(0, 12), padx=18, fill="x")
        self.history_box.configure(state="disabled")

        self._enable_drag_and_drop()
        self._update_system_status()
        self.after(500, self._start_warmup)

    def _start_warmup(self):
        t = threading.Thread(target=self._warmup_worker, daemon=True)
        t.start()

    def _warmup_worker(self):
        warm_model_cache()
        if predictions.TF_IMPORT_ERROR is not None:
            self.after(0, self._show_tf_error, str(predictions.TF_IMPORT_ERROR))

    def _show_tf_error(self, error_msg):
        message = (
            "TensorFlow is not available in this Python environment.\n\n"
            f"Error: {error_msg}\n\n"
            "This project requires Python 3.10 and .venv310.\n"
            "Run:  .\\.venv310\\Scripts\\python.exe mainGUI.py\n"
            "Or double-click:  run_gui.bat"
        )
        self.info_label.configure(text=message, text_color="#ff4d5e", wraplength=700)
        self.predict_btn.configure(state="disabled")
        self.system_label.configure(text="TensorFlow missing — use .venv310", text_color="#ff4d5e")

    def _enable_drag_and_drop(self):
        if DND_FILES is None:
            return
        for widget in (self, self.main_frame, self.frame2):
            try:
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self.drop_image)
            except Exception:
                pass

    def _update_system_status(self):
        """Starts a background thread to fetch system status without blocking the GUI."""
        t = threading.Thread(target=self._system_status_worker, daemon=True)
        t.start()

    def _system_status_worker(self):
        """Fetches CPU/GPU/RAM stats in a background thread."""
        parts = []
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                device_count = pynvml.nvmlDeviceGetCount()
                if device_count > 0:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    vram_used_mb = mem.used / (1024**2)
                    vram_total_mb = mem.total / (1024**2)
                    parts.append(
                        f"GPU {util.gpu:.0f}% | VRAM {vram_used_mb:.0f}/{vram_total_mb:.0f} MB"
                    )
                else:
                    parts.append("No GPU detected")
            except pynvml.NVMLError:
                parts.append("GPU status unavailable")  # e.g. driver not running
            finally:
                try:
                    pynvml.nvmlShutdown()
                except pynvml.NVMLError:
                    pass  # Shutdown can fail if init failed
        else:
            parts.append("GPU status unavailable (pynvml missing)")

        if psutil is not None:
            try:
                memory = psutil.virtual_memory()
                # Note: first call to cpu_percent is non-blocking and may be 0.0
                parts.append(f"CPU {psutil.cpu_percent():.0f}% | RAM {memory.percent:.0f}%")
            except Exception:
                parts.append("CPU/RAM status unavailable")

        status_text = "   ".join(parts)
        # Schedule the UI update on the main thread
        self.after(0, self._finish_system_status_update, status_text)

    def _finish_system_status_update(self, status_text):
        """Updates the system status label and schedules the next check."""
        self.system_label.configure(text=status_text)
        # Schedule the next update cycle
        self.after(2000, self._update_system_status)

    def _display_ctk_image(self, label, image, max_size=(270, 270)):
        try:
            ctk_image = ctk.CTkImage(light_image=image, dark_image=image, size=max_size)
            label.configure(image=ctk_image, text="")
            label.image = ctk_image
        except Exception as e:
            print(f"[GUI] image display error (safe to ignore): {e}")
            try:
                label.configure(image="", text="Image unavailable")
            except Exception:
                pass

    def _display_image_from_array(self, label, array, max_size=(270, 270)):
        self._display_ctk_image(label, Image.fromarray(array), max_size=max_size)

    def _set_label_image(self, label, path, max_size=(270, 270)):
        if path.lower().endswith(".dcm"):
            image_array = load_xray_rgb(path)
            self._display_image_from_array(label, image_array, max_size=max_size)
            return

        image = Image.fromarray(load_xray_rgb(path))
        self._display_ctk_image(label, image, max_size=max_size)

    def _reset_results(self):
        self.save_label.configure(text="")
        self.res_label.configure(text="")
        self.res2_label.configure(text="")
        self.confidence_label.configure(text="Confidence: --")
        self.confidence_bar.set(0)
        try:
            self.heatmap_image.configure(image="", text="Heatmap preview")
        except Exception:
            pass
        self.heatmap_image.image = None
        self.save_btn.pack_forget()
        self.save_label.pack_forget()

    def _load_selected_image(self, path):
        """Load a new image — always fully resets state, even mid-prediction."""
        # Hard-reset: if predicting, cancel the display (thread will finish safely)
        self.is_predicting = False
        self.current_image_path = path

        # Clear all result labels
        self._reset_results()

        # Explicitly detach old image from heatmap panel
        try:
            self.heatmap_image.configure(image="", text="Heatmap preview")
            self.heatmap_image.image = None
        except Exception:
            pass

        # Load and display new image
        self._set_label_image(self.display_image, self.current_image_path, max_size=(270, 270))
        self.predict_btn.configure(state="normal")
        self.loading_bar.set(0)
        self.loading_bar.stop()

    def upload_image(self):
        f_types = [("Image Files", "*.png *.jpg *.jpeg *.webp *.jfif *.dcm")]
        selected = filedialog.askopenfilename(filetypes=f_types, initialdir=project_folder)

        if selected:
            self._load_selected_image(selected)

    def drop_image(self, event):
        paths = self.tk.splitlist(event.data)
        valid_extensions = (".png", ".jpg", ".jpeg", ".webp", ".jfif", ".dcm", ".bmp")
        for path in paths:
            if path.lower().endswith(valid_extensions) and os.path.exists(path):
                self._load_selected_image(path)
                break

    def predict_gui(self):
        if self.is_predicting:
            return  # ignore clicks while busy
        if not self.current_image_path:
            return
            
        self.is_predicting = True
        self.res_label.configure(text="Scanning...", text_color="#9fb3c8")
        self.res2_label.configure(text="")
        self.confidence_label.configure(text="Confidence: --")
        self.confidence_bar.set(0)
        self.predict_btn.configure(state="disabled")
        self.loading_bar.start()

        t = threading.Thread(
            target=self._prediction_worker,
            args=(self.current_image_path,),
            daemon=True
        )
        t.start()

    def _prediction_worker(self, image_path):
        try:
            # Guard: if image changed while we were waiting, abort silently
            if image_path != self.current_image_path:
                return

            from predictions import predict_fracture_routed
            body_part_result, fracture_data, routing_info = predict_fracture_routed(
                image_path, debug=True
            )
            
            heatmap_path    = None
            heatmap_message = ""
            
            if isinstance(fracture_data, dict):
                crack_severity = ""
                if fracture_data.get("crack_analysis"):
                    ca = fracture_data["crack_analysis"]
                    crack_severity = ca.get("severity", "none") if isinstance(ca, dict) else getattr(ca, "severity", "none")

                if crack_severity in ("moderate", "severe"):
                    heatmap_path, heatmap_message = self._create_crack_overlay(
                        image_path, severity=crack_severity
                    )

                if heatmap_path is None:
                    label = fracture_data.get("label", "normal")
                    class_index = 0 if label == "fractured" else 1
                    heatmap_path, heatmap_message = self._create_heatmap(
                        image_path, body_part_result, class_index=class_index
                    )

                if heatmap_path is None:
                    heatmap_path, heatmap_message = self._create_crack_overlay(
                        image_path, severity=crack_severity or "none"
                    )
                    
            # Only update UI if this image is still the current one
            if image_path == self.current_image_path:
                self.after(0, self._finish_prediction,
                           body_part_result, fracture_data,
                           heatmap_path, heatmap_message, routing_info)

        except Exception as exc:
            import traceback
            traceback.print_exc()
            if image_path == self.current_image_path:
                self.after(0, self._prediction_failed, str(exc))
        finally:
            # ALWAYS reset — no matter what happened
            self.is_predicting = False

    def _create_crack_overlay(self, image_path, severity="none"):
        try:
            from advanced_enhancer import enhance_grayscale_array
            from crack_segmentation import render_segmentation_overlay, segment_cracks
            from medical_image import load_xray_grayscale

            gray = load_xray_grayscale(image_path)
            enhanced = enhance_grayscale_array(gray)
            mask = segment_cracks(enhanced, sensitivity=0.55)
            overlay = render_segmentation_overlay(enhanced, mask, severity=severity)

            os.makedirs(results_folder, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            stamp = int(time.time())
            overlay_path = os.path.join(results_folder, f"{base_name}_seg_{stamp}.png")
            cv2.imwrite(overlay_path, overlay)
            return overlay_path, ""
        except Exception as exc:
            return None, f"Segmentation unavailable: {exc}"

    def _create_heatmap(self, image_path, body_part_result, class_index=0):
        try:
            model, img_array = get_heatmap_model_and_input(image_path, body_part_result)
            if model is None or img_array is None:
                return None, "Heatmap unavailable: model not found"

            os.makedirs(results_folder, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            stamp = int(time.time())
            raw_path = os.path.join(results_folder, f"{base_name}_heatmap_{stamp}.png")
            overlay_path = os.path.join(results_folder, f"{base_name}_overlay_{stamp}.png")

            generated = generate_heatmap(model, img_array, raw_path, class_index=class_index)
            if generated is None:
                return None, "Heatmap unavailable: install tf-explain"

            overlay_heatmap(image_path, raw_path, overlay_path)
            return overlay_path, ""
        except Exception as exc:
            return None, f"Heatmap unavailable: {exc}"

    def _finish_prediction(self, body_part_result, fracture_data, heatmap_path, heatmap_message, routing_info=None):
        self.is_predicting = False
        self.loading_bar.stop()
        self.loading_bar.set(0)
        self.predict_btn.configure(state="normal")

        if isinstance(fracture_data, dict):
            fracture_result = fracture_data["label"]
            confidence = fracture_data["confidence"]
            probs = fracture_data.get("probabilities", {})
        else:
            fracture_result = str(fracture_data)
            confidence = 0.0
            probs = {}

        routing = ""
        if isinstance(fracture_data, dict):
            route = fracture_data.get("routing", {})
            if route.get("fracture_model"):
                routing = f"  |  Model: {route['fracture_model']}"
                if route.get("routed_via") == "top2_fallback":
                    routing += " (top-2 fallback)"

        # Clear the "Scanning..." text now that prediction is finished
        self.res_label.configure(text="")

        if fracture_result == "fractured":
            self.res2_label.configure(
                text_color="#ff4d5e",
                text=f"Result: FRACTURED ({confidence:.1f}% risk)",
            )
        elif fracture_result in ("possibly_normal", "suspected_fracture"):
            self.res2_label.configure(
                text_color="#ffd166",
                text=f"Result: SUSPECTED FRACTURE — Review Required ({confidence:.1f}% risk)",
            )
        elif fracture_result == "normal":
            self.res2_label.configure(
                text_color="#38d996",
                text=f"Result: Normal ({confidence:.1f}% confidence)",
            )
        else:
            self.res2_label.configure(text_color="#ffd166", text=str(fracture_result))

        if fracture_result in ("fractured", "suspected_fracture", "possibly_normal"):
            bar_val = max(0.0, min(probs.get("fractured", confidence / 100.0), 1.0))
        else:
            bar_val = max(0.0, min(1.0 - probs.get("fractured", 0.0), 1.0))
        self.confidence_bar.set(bar_val)

        prob_text = ""
        if probs:
            prob_text = (
                f"  |  fused: {probs.get('fractured', 0):.3f}  "
                f"CNN: {probs.get('cnn_fractured', 0):.3f}  "
                f"normal: {probs.get('normal', 0):.3f}"
            )

        uncertainty = fracture_data.get("uncertainty", {}) if isinstance(fracture_data, dict) else {}
        unc_text = ""
        if uncertainty:
            reliable = uncertainty.get("reliable", True)
            std_val = uncertainty.get("ensemble_std", 0.0)
            unc_text = f"  |  sigma={std_val:.3f} {'OK' if reliable else 'HIGH'}"

        models_text = ""
        if isinstance(fracture_data, dict) and fracture_data.get("models"):
            models_text = f"  |  {', '.join(fracture_data['models'])}"

        self.confidence_label.configure(
            text=f"Confidence: {confidence:.1f}%{prob_text}{unc_text}{models_text}"
        )

        if heatmap_path:
            self._set_label_image(self.heatmap_image, heatmap_path, max_size=(270, 270))
        else:
            self.heatmap_image.configure(image=None, text=heatmap_message or "Heatmap unavailable")
            self.heatmap_image.image = None

        self._add_history(body_part_result, fracture_result, confidence)
        self.save_btn.pack(pady=8, padx=1)
        self.save_label.pack(pady=5, padx=20)

    def _prediction_failed(self, message):
        self.is_predicting = False
        self.loading_bar.stop()
        self.loading_bar.set(0)
        self.predict_btn.configure(state="normal")
        self.res_label.configure(text="Prediction failed", text_color="#ffd166")
        self.res2_label.configure(text=message, text_color="#ff4d5e")
        self.heatmap_image.configure(image=None, text="Heatmap unavailable")
        self.heatmap_image.image = None

    def _add_history(self, body_part, result, confidence):
        name = os.path.basename(self.current_image_path)
        stamp = datetime.now().strftime("%H:%M:%S")
        self.history.insert(0, f"{stamp} | {name} | {body_part} | {result} | {confidence:.2f}%")
        self.history = self.history[:20]

        self.history_box.configure(state="normal")
        self.history_box.delete("1.0", "end")
        self.history_box.insert("1.0", "\n".join(self.history))
        self.history_box.configure(state="disabled")

    def save_result(self):
        tempdir = filedialog.asksaveasfilename(
            parent=self,
            initialdir=os.path.join(project_folder, "PredictResults"),
            title="Save Report Image",
            defaultextension=".png"
        )
        if tempdir:
            try:
                window = pygetwindow.getWindowsWithTitle("Bone Fracture Detection")[0]
                left, top = window.topleft
                right, bottom = window.bottomright

                pyautogui.screenshot(tempdir)
                im = Image.open(tempdir)
                im = im.crop((left + 10, top + 35, right - 10, bottom - 10))
                im.save(tempdir)
                self.save_label.configure(
                    text_color="white",
                    text="Report Saved Successfully!",
                    font=(ctk.CTkFont("Roboto"), 14)
                )
            except Exception:
                self.save_label.configure(
                    text_color="red",
                    text="Error saving image.",
                    font=(ctk.CTkFont("Roboto"), 14)
                )

    def open_image_window(self):
        rules_path = os.path.join(folder_path, "rules.jpeg")
        if os.path.exists(rules_path):
            im = Image.open(rules_path)
            im = im.resize((700, 700))
            im.show()


if __name__ == "__main__":
    app = App()
    app.mainloop()
