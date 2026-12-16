# Keep ONNX Runtime JNI classes and callbacks
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Keep CameraX JNI / reflection hooks
-keep class androidx.camera.** { *; }

# Keep Services and BroadcastReceivers
-keep class com.adventure.copilot.service.** { *; }
