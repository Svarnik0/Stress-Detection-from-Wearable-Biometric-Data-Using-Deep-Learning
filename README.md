# Setup Instructions

## 1. Install Required Software

Before running the project, install:

- Python 3.x
- Git
- Git LFS

Install Git LFS:

```powershell
git lfs install
```

---

## 2. Clone the Repository

Navigate to the directory where you want to store the project:

```powershell
cd C:\Users\<YourUsername>\PycharmProjects
```

Clone the repository:

```powershell
git clone https://github.com/Svarnik0/Biometric-Analysis-from-Wearables-for-Detecting-Stress-Fatigue-Mental-Health-Indicators.git
```

Enter the project directory:

```powershell
cd Biometric-Analysis-from-Wearables-for-Detecting-Stress-Fatigue-Mental-Health-Indicators
```

Download the large files stored with Git LFS:

```powershell
git lfs pull
```

This downloads the large dataset files and model files stored through Git LFS.

---

## 3. Create a Virtual Environment

Create a Python virtual environment:

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\activate
```

After activation, your terminal should show something similar to:

```text
(venv) PS C:\Users\<YourUsername>\PycharmProjects\Biometric-Analysis-from-Wearables-for-Detecting-Stress-Fatigue-Mental-Health-Indicators>
```

---

## 4. Install Python Dependencies

Install all required Python packages:

```powershell
pip install -r requirements.txt
```

---

## 5. Configure PyCharm

1. Open PyCharm.
2. Select **Open Project**.
3. Choose the cloned repository folder.
4. Configure the Python interpreter:

```
<project-folder>\venv\Scripts\python.exe
```

5. Allow PyCharm to finish indexing the project.

---

## 6. Verify Git LFS Files

Check that all large files have been downloaded:

```powershell
git lfs ls-files
```

If any files are missing, run:

```powershell
git lfs pull
```

---

## 7. Run the Project

Activate the virtual environment:

```powershell
.\venv\Scripts\activate
```

Run the required Python script:

```powershell
python <script_name>.py
```

Alternatively, run the desired file directly from PyCharm.

---

# Updating the Repository

Before pushing changes:

```powershell
git add .
git commit -m "Describe your changes"
git push
```

Large files tracked by Git LFS will automatically be uploaded through Git LFS.

---

# Notes

- The `venv` folder is not included in the repository because virtual environments are machine-specific.
- After cloning the repository, a new virtual environment must be created.
- The dataset and other large files are managed using Git LFS.
- Make sure Git LFS is installed before cloning or downloading the project files.
