# Solar PV Monitor: Android app

The Android app is a thin native shell, a full-screen WebView. It contains the same app that the backend serves at `http://<server>:8000/`. The files from `backend/web` are copied into the APK at build time, so the browser version and the phone app always match.

## Get the APK

### Option A: GitHub Actions (no Android Studio needed, about 5 minutes)

1. Create a GitHub repository and push this whole project, including the `.github` folder:
   ```bash
   git init
   git add .
   git commit -m "Solar PV AI"
   git branch -M main
   git remote add origin https://github.com/<you>/solar-pv-ai.git
   git push -u origin main
   ```
   The CSV data and trained models are excluded by `.gitignore`, so the push stays small.
2. On GitHub, open **Actions**, then **Build Android APK**, then **Run workflow**.
3. When the run turns green, open it and download **SolarPVMonitor-apk** from *Artifacts*. Unzip it to get `app-debug.apk`.

### Option B: Android Studio

**File → Open** the `android/` folder, wait for Gradle to sync, then **Build → Build APK(s)**. The APK is saved to `android/app/build/outputs/apk/debug/app-debug.apk`.

## Install on the phone

1. Copy `app-debug.apk` to the phone (USB, Drive or WhatsApp to yourself) and tap it.
2. Allow **Install unknown apps** for the app you opened it from.
3. Open **Solar PV Monitor**, go to **Settings**, and enter the server address, e.g. `http://192.168.1.10:8000`. Use your laptop's IPv4 address from `ipconfig`. Then tap **Save and connect**.
4. The phone and laptop must be on the **same Wi-Fi**. The backend must be started with `--host 0.0.0.0`, and Windows Firewall must allow Python.

## No APK yet? Use it as an installable web app

On the phone, open `http://<laptop-ip>:8000/` in **Chrome**, then **⋮**, then **Add to Home screen**. It opens full-screen like an app, with the same screens.
