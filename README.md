# Duct Occupancy Estimation with Perspective Rectification

A sophisticated Python-based computer vision system for **estimating cable occupancy inside ducts** using **LabelMe annotations**, **homography-based perspective rectification**, and **advanced area analysis**. The system processes both **rectangular** and **circular** ducts, generating normalized frontal views, comprehensive occupancy statistics, and detailed visualizations.

## 🎯 System Overview

This system processes LabelMe-annotated images to:

1. **Detect and classify ducts** (`Rectangular Duct` or `Circular Duct`) and **cables** (`Cable`)
2. **Apply geometric rectification** using projective homography to transform perspective views into frontal cross-sections
3. **Calculate precise occupancy metrics**:
   - Total duct area (in pixels²)
   - Cable area within inner region (80% of duct area, excluding 20% boundary margin)
   - Occupancy percentage = `(Cable Area / Inner Duct Area) × 100`
4. **Generate comprehensive outputs**:
   - Rectified frontal view images
   - Detailed CSV reports with statistics
   - Comparative boxplot visualizations by duct type
   - Execution logs for monitoring

---

## 🧰 Technology Stack

### Core Libraries
- **Python 3.12** — Main programming language
- **OpenCV (cv2)** — Computer vision, image processing, and geometric transformations
- **NumPy** — Numerical computations and array operations
- **Matplotlib** — Data visualization and statistical plotting
- **Pandas** — Data manipulation and CSV handling

### Utilities & Infrastructure
- **python-dotenv** — Environment variable management
- **tqdm** — Progress bar visualization for batch processing
- **Pathlib** — Modern file path handling
- **JSON/CSV** — Data serialization and structured I/O
- **Docker** — Containerized deployment
- **Logging** — Comprehensive execution monitoring

---

## ⚙️ System Requirements

### Prerequisites
- **Python ≥ 3.10** (tested with Python 3.12)
- **pip** package manager
- **Git** for repository cloning
- (Optional) **Docker Desktop** for containerized execution

### Python Dependencies
All required packages are specified in `requirements.txt`:

```text
opencv-python      # Computer vision and image processing
numpy              # Numerical computations
matplotlib         # Data visualization
pandas             # Data manipulation
python-dotenv      # Environment configuration
tqdm               # Progress indicators (note: requirements.txt shows "tdqm" - typo)
```

### System Dependencies (Docker)
When using Docker, the following system libraries are automatically installed:
- `libgl1` — OpenGL library for OpenCV
- `libglib2.0-0` — Core library for OpenCV functionality

---

## 💻 Installation & Setup

### Method 1: Local Python Installation

#### 1. Clone the Repository
```bash
git clone https://github.com/AparedezO/Occupancy-Estimation-with-Perspective-Rectification.git
cd Occupancy-Estimation-with-Perspective-Rectification
```

#### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# or
venv\Scripts\activate           # Windows
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### Method 2: Docker Container (Recommended for Production)

#### Build the Docker Image
```bash
docker build -t occupancy-estimation:latest .
```

#### Run the Container
```bash
docker run --rm \
  -v "${PWD}/Original_Dataset_Labeling:/app/Original_Dataset_Labeling" \
  -v "${PWD}/Report:/app/Report" \
  -v "${PWD}/output_frontal_proportional_rectified:/app/output_frontal_proportional_rectified" \
  -v "${PWD}/src:/app/src" \
  occupancy-estimation:latest
```

### Verify Installation
Run the system to verify everything is working:
```bash
python src/main.py
```

Expected output: Processing progress with tqdm progress bar and results in `Report/` directory.

---

## 🧩 Core Features

### Duct Processing Capabilities
- ✅ **Multi-format support**: Handles both **rectangular** and **circular** ducts
- ✅ **Advanced rectification**: Uses OpenCV homography (`cv2.findHomography`) for precise geometric transformation
- ✅ **Perspective correction**: Transforms angled views into normalized frontal cross-sections
- ✅ **Intelligent area analysis**: Calculates occupancy within inner 80% region (excluding 20% boundary margin)

### Data Processing & Quality
- ✅ **Robust error handling**: Comprehensive logging and graceful failure management
- ✅ **Batch processing**: Automated processing of entire datasets with progress tracking
- ✅ **Data validation**: Filters out invalid annotations and noisy data
- ✅ **Cable area optimization**: Applies √0.8 scaling factor for realistic cable packing simulation

### Output Generation
- ✅ **Visual outputs**: Clean frontal cross-sections with color-coded overlays (blue=duct, green=cables)
- ✅ **Statistical reports**: Detailed CSV with area measurements and occupancy percentages
- ✅ **Comparative analysis**: Boxplot visualizations comparing occupancy by duct type
- ✅ **Execution monitoring**: Comprehensive logging with timestamps and status indicators

---

## ⚙️ Configuration Parameters

The system uses configurable parameters defined in `src/config.py`. These can be customized via environment variables or direct modification:

### Core Processing Parameters

| Parameter | Default | Environment Variable | Description |
|-----------|---------|---------------------|-------------|
| `OUT_SIZE` | 512 | `OUT_SIZE` | Output image dimensions (512×512 pixels) |
| `INNER_PAD` | 40 | `INNER_PAD` | Internal padding for output images (40 pixels) |
| `INNER_RATIO` | 0.80 | `INNER_RATIO` | Inner area ratio for occupancy calculation (80% of duct area) |
| `MIN_CABLE_AREA` | 4 | `MIN_CABLE_AREA` | Minimum cable area threshold in pixels² |

### Directory Configuration

| Parameter | Default | Environment Variable | Description |
|-----------|---------|---------------------|-------------|
| `BASE_DIR` | `Original_Dataset_Labeling` | `BASE_DIR` | Input directory for images and JSON files |
| `OUTPUT_DIR` | `output_frontal_proportional_rectified` | `OUTPUT_DIR` | Output directory for processed images |
| `REPORT_DIR` | `Report` | `REPORT_DIR` | Directory for CSV reports and visualizations |

### Label Classes

The system recognizes these specific label classes:
- **`"Circular Duct"`** — Circular duct annotations
- **`"Rectangular Duct"`** — Rectangular duct annotations  
- **`"Cable"`** — Cable annotations

### Environment Configuration

Create a `.env` file to override default parameters:
```bash
OUT_SIZE=512
INNER_PAD=40
INNER_RATIO=0.80
MIN_CABLE_AREA=4
BASE_DIR=./my_dataset
OUTPUT_DIR=./my_output
REPORT_DIR=./my_reports
```

---

## 🧠 Technical Methodology

### 1. Image Processing Pipeline

#### Rectangular Duct Processing
1. **Contour Detection**: Uses `cv2.findContours()` to extract duct boundaries
2. **Polygon Approximation**: Applies `cv2.approxPolyDP()` with 2% epsilon to approximate to 4 corners
3. **Corner Ordering**: Implements consistent corner ordering (top-left → top-right → bottom-right → bottom-left)
4. **Aspect Ratio Calculation**: Computes width-to-height ratio for proper scaling
5. **Homography Computation**: Calculates 3×3 transformation matrix using `cv2.findHomography()`

#### Circular Duct Processing
1. **Circle Detection**: Uses `cv2.minEnclosingCircle()` to find bounding circle
2. **Region Cropping**: Extracts circular region with 2-pixel margin
3. **Scaling**: Resizes to standardized dimensions maintaining circular properties
4. **Inner Mask Generation**: Creates circular mask for 80% inner area analysis

### 2. Geometric Transformation

For rectangular ducts, a 3×3 homography matrix `H` is computed:
```
H = cv2.findHomography(src_quad, dst_quad)
```

This transforms perspective coordinates to frontal view:
```
(x', y', w') = H · (x, y, 1)
```

Applied via:
```python
rectified = cv2.warpPerspective(mask, H, (width, height))
```

### 3. Cable Area Analysis

#### Area Calculation
- **Inner Region**: Uses 80% of duct area (excludes 20% boundary margin)
- **Cable Filtering**: Removes cables smaller than `MIN_CABLE_AREA` (4 pixels²)
- **Contour Shrinking**: Applies √0.8 scaling factor for realistic packing:
  ```python
  cc_s = shrink_contour(cc, math.sqrt(0.8))
  ```

#### Occupancy Formula
```
occupancy_percent = (cable_area_px² / inner_duct_area_px²) × 100
```

### 4. Output Generation

#### Visual Outputs
- **Rectified Images**: 512×512 frontal views with color coding
  - 🔵 Blue: Duct boundaries
  - 🟢 Green: Cable regions
  - ⚫ Black: Text annotations and borders

#### Statistical Reports
- **CSV Report**: `occupancy_results.csv` with detailed metrics
- **Boxplot**: `occupancy_boxplot.png` comparing distributions by duct type
- **Execution Log**: `execution.log` with processing timestamps and status

---

## 📊 Dataset Statistics & Results

### Processed Dataset Overview
Based on the actual execution results from the included dataset:

| Metric | Value |
|--------|-------|
| **Total JSON Files** | 173 annotation files |
| **Successfully Processed** | 131 valid results |
| **Processing Time** | ~15 seconds (Docker execution) |
| **Output Images Generated** | 131 rectified images |

### Occupancy Distribution by Duct Type

#### Rectangular Ducts
- **Count**: 84 ducts
- **Occupancy Range**: 0.0% - 79.6%
- **High Occupancy Examples**:
  - `24e5c39d-10e8-4d37-bebf-058e70f8c952`: 77.5%
  - `2312bd01-2e82-41fc-8ac4-bd4ac1333ec5_3`: 75.4%
  - `2312bd01-2e82-41fc-8ac4-bd4ac1333ec5_2`: 72.8%

#### Circular Ducts  
- **Count**: 47 ducts
- **Occupancy Range**: 0.0% - 58.4%
- **High Occupancy Examples**:
  - `072b897b-7c3d-4648-89c5-fb544f5211b5_3`: 56.4%
  - `0f0b6e12-c2b7-4f48-9cb3-6ab731b2fc47`: 36.3%
  - `0f0b6e12-c2b7-4f48-9cb3-6ab731b2fc47_2`: 35.1%

#### Empty Ducts (0% Occupancy)
- **Count**: 23 ducts
- **Examples**: `12bdc28f-02fc-4adf-95d1-fb4072856959`, `16fa88d8-1528-4353-b354-0f7ed94b8720_2`, `1e088d8f-8828-483c-8ac6-cb484bb9ed44`

### Area Measurements
- **Duct Areas**: Range from ~28,000 to ~109,000 pixels²
- **Cable Areas**: Range from 0 to 79,821 pixels²  
- **Inner Analysis Region**: 80% of total duct area (20% boundary margin excluded)

---

## 📂 Project Structure

```
Occupancy-Estimation-with-Perspective-Rectification/
│
├── Original_Dataset_Labeling/          # Input dataset (173 JSON files)
│   ├── *.jpg / *.png                   # Source images
│   └── *.json                          # LabelMe annotations
│
├── output_frontal_proportional_rectified/  # Generated rectified images
│   ├── *_frontal_rectified.jpg         # Rectangular duct outputs
│   └── *_frontal_circular.jpg          # Circular duct outputs
│
├── Report/                             # Analysis results
│   ├── occupancy_results.csv           # Detailed metrics (131 rows)
│   ├── occupancy_boxplot.png           # Statistical visualization
│   └── execution.log                   # Processing logs
│
├── docs/                               # Documentation examples
│   ├── example_frontal.png             # Sample rectified image
│   └── example_boxplot.png             # Sample visualization
│
├── src/                                # Source code
│   ├── main.py                         # Entry point & orchestration
│   ├── config.py                       # Configuration & parameters
│   ├── processing.py                   # Core image processing logic
│   └── visualization.py                # Plot generation & graphics
│
├── requirements.txt                    # Python dependencies
├── Dockerfile                          # Container configuration
└── README.md                           # This documentation
```

---

## 🚀 Usage Instructions

### Basic Usage

1. **Prepare your dataset**: Place LabelMe `.json` files and corresponding images (`.jpg`/`.png`) in:
```
Original_Dataset_Labeling/
```

2. **Run the processing**:
   ```bash
python src/main.py
```

3. **Monitor progress**: Watch the tqdm progress bar showing processing status

4. **Review results**: Check outputs in:
   - `output_frontal_proportional_rectified/` — Rectified images
   - `Report/` — CSV reports and visualizations

### Expected Console Output
```
🔍 Searching for JSON files in: /path/to/Original_Dataset_Labeling
Processing ducts: 100%|██████████| 131/131 [00:15<00:00,  8.73it/s]
✅ Results saved to: /path/to/Report/occupancy_results.csv
📈 Boxplot successfully saved in: /path/to/Report
🎯 All done. Files generated inside the 'Report' folder.
```

### Input Requirements
- **Image formats**: JPG or PNG
- **Annotation format**: LabelMe JSON files
- **Required labels**: `"Circular Duct"`, `"Rectangular Duct"`, `"Cable"`
- **File naming**: JSON and image files must have matching base names

---

## 🔧 Troubleshooting

### Common Issues and Solutions

#### 1. Missing Image Files
**Error**: `[❌] No image found for {filename}, skipping`
**Solution**: Ensure both `.json` and corresponding image files (`.jpg`/`.png`) exist with matching names

#### 2. No Labeled Shapes Found
**Error**: `[!] No labeled shapes found, skipping`
**Solution**: Verify LabelMe JSON files contain valid `"shapes"` array with proper annotations

#### 3. Duct Detection Failures
**Error**: `[!] No duct label found, skipping`
**Solution**: Ensure annotations use exact labels: `"Circular Duct"` or `"Rectangular Duct"`

#### 4. Rectangular Duct Approximation Issues
**Error**: `[!] Rectangular duct did not approximate to 4 points; skipping`
**Solution**: Check that rectangular duct annotations form proper quadrilaterals (4 distinct corners)

#### 5. Homography Computation Failures
**Error**: `[!] Homography computation failed, skipping`
**Solution**: Verify duct corners are not collinear and form a valid perspective quadrilateral

#### 6. No Valid Results Generated
**Warning**: `⚠️ No valid results generated`
**Solution**: Check that at least one image processes successfully; review error logs for specific issues

### Log Analysis
Check `Report/execution.log` for detailed processing information:
- Processing timestamps
- Success/failure status for each file
- Specific error messages
- Performance metrics

### Performance Optimization
- **Large datasets**: Processing time scales linearly with number of images
- **Memory usage**: Each image processed individually to minimize memory footprint
- **Error recovery**: System continues processing even if individual files fail

---

## 📊 Output Files

| File | Description | Location |
|------|-------------|----------|
| `*_frontal_rectified.jpg` | Rectified frontal view (rectangular ducts) | `output_frontal_proportional_rectified/` |
| `*_frontal_circular.jpg` | Rectified frontal view (circular ducts) | `output_frontal_proportional_rectified/` |
| `occupancy_results.csv` | Detailed metrics and statistics (131 rows) | `Report/` |
| `occupancy_boxplot.png` | Statistical comparison by duct type | `Report/` |
| `execution.log` | Processing logs with timestamps | `Report/` |

### CSV Output Format

The `occupancy_results.csv` contains the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `filename` | String | Base filename (without extension) |
| `duct_type` | String | `"rect"` or `"circ"` |
| `duct_area_px2` | Integer | Total duct area in pixels² |
| `cable_area_px2` | Integer | Cable area in pixels² (after shrinking) |
| `occupancy_percent` | Float | Occupancy percentage (0.0-100.0) |

### Real Data Examples

| filename | duct_type | duct_area_px2 | cable_area_px2 | occupancy_percent |
|----------|-----------|---------------|----------------|-------------------|
| `05092208-f1bc-4501-ada7-4e2b29f43b29` | rect | 92728 | 20527 | 22.14 |
| `072b897b-7c3d-4648-89c5-fb544f5211b5_3` | circ | 93981 | 52968 | 56.36 |
| `24e5c39d-10e8-4d37-bebf-058e70f8c952` | rect | 30794 | 23867 | 77.51 |
| `12bdc28f-02fc-4adf-95d1-fb4072856959` | rect | 62972 | 0 | 0.00 |

---

## 🧪 Testing & Validation

### Quick Test
Run the system with the included dataset to verify functionality:
```bash
python src/main.py
```

### Expected Results
- **Processing**: 131 images processed successfully
- **Outputs**: All files generated in `Report/` and `output_frontal_proportional_rectified/`
- **Console**: Progress bar and completion messages
- **Logs**: Detailed execution log with timestamps

### Docker Testing
```bash
docker build -t occupancy-estimation:latest .
docker run --rm -v "${PWD}/Original_Dataset_Labeling:/app/Original_Dataset_Labeling" -v "${PWD}/Report:/app/Report" -v "${PWD}/output_frontal_proportional_rectified:/app/output_frontal_proportional_rectified" -v "${PWD}/src:/app/src" occupancy-estimation:latest
```

---

## 📷 Example Visualizations

| Component | Description | File |
|-----------|-------------|------|
| **Rectified Duct View** | Color-coded frontal cross-section showing duct (blue) and cables (green) | ![Frontal Rectified Example](docs/example_frontal.png) |
| **Statistical Analysis** | Boxplot comparing occupancy distributions by duct type | ![Occupancy Boxplot](docs/example_boxplot.png) |

---

## 🧑‍🔬 Technical Implementation

### Core Algorithms
- **Perspective-to-frontal projection** via OpenCV homography
- **Mask-based area computation** with morphological operations
- **Contour analysis** with intelligent filtering and shrinking
- **Statistical synthesis** with comparative visualization

### Key Technical Features
- **Robust error handling** with comprehensive logging
- **Batch processing** with progress tracking
- **Configurable parameters** via environment variables
- **Multi-format support** for different duct geometries

---

## 🧾 License

This project is licensed under the MIT License.
You are free to use, modify, and distribute with attribution.

---

## 💡 Potential Future Enhancements

Based on the current implementation, potential improvements could include:
- **Automatic corner detection** using Hough transforms or edge-fitting algorithms
- **Support for elliptical ducts** with elliptical homography transformations
- **3D occupancy modeling** integration for volumetric analysis
- **Real-world unit calibration** from reference markers for physical measurements
- **Machine learning integration** for automated duct detection and classification

---
