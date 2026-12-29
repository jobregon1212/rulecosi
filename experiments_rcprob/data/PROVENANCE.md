
<!-- appended by prepare_datasets.py -->

## glass
- instances: 214 (dropped 0 rows with NA)
- attributes: 9
- classes: 6, IR 8.44
- label map: {np.int64(1): 0, np.int64(2): 1, np.int64(3): 2, np.int64(5): 3, np.int64(6): 4, np.int64(7): 5}
- UCI 42. 6 classes present (class 4 is empty in the data).

## new-thyroid
- instances: 215 (dropped 0 rows with NA)
- attributes: 5
- classes: 3, IR 5.0
- label map: {np.int64(1): 0, np.int64(2): 1, np.int64(3): 2}
- UCI thyroid-disease/new-thyroid.data. Class is column 0 in the source.

## magic
- instances: 19020 (dropped 0 rows with NA)
- attributes: 10
- classes: 2, IR 1.84
- label map: {'g': 0, 'h': 1}
- UCI 159. All continuous. Target g/h -> 0/1.

## adult
- instances: 45222 (dropped 3620 rows with NA)
- attributes: 14
- classes: 2, IR 3.03
- label map: {'<=50K': 0, '>50K': 1}
- UCI 2. Target has '.'-suffixed variants in the test split; normalised below.

## htru2
- instances: 17898 (dropped 0 rows with NA)
- attributes: 8
- classes: 2, IR 9.92
- label map: {np.int64(0): 0, np.int64(1): 1}
- UCI 372. Imbalanced, IR ~9.9.

<!-- appended by prepare_datasets.py -->

Minimum class-support threshold applied: **10 instances**.

## ecoli
- instances: 327
- attributes: 7
- classes: 5 (source had 8)
- imbalance ratio: 7.15
- rows dropped for missing values: 0
- rows dropped by support rule: 9
- classes removed by support rule: `imL` (2 inst.), `imS` (2 inst.), `omL` (5 inst.)
- label map: {'cp': 0, 'im': 1, 'imU': 2, 'om': 3, 'pp': 4}
- UCI 39. Original 8 classes; rare ones removed by support rule.

## yeast
- instances: 1479
- attributes: 8
- classes: 9 (source had 10)
- imbalance ratio: 23.15
- rows dropped for missing values: 0
- rows dropped by support rule: 5
- classes removed by support rule: `ERL` (5 inst.)
- label map: {'CYT': 0, 'EXC': 1, 'ME1': 2, 'ME2': 3, 'ME3': 4, 'MIT': 5, 'NUC': 6, 'POX': 7, 'VAC': 8}
- UCI 110. Original 10 classes; rare ones removed by support rule.

<!-- appended by prepare_datasets.py -->

Minimum class-support threshold applied: **10 instances**.

## spambase
- instances: 4601
- attributes: 57
- classes: 2 (source had 2)
- imbalance ratio: 1.54
- rows dropped for missing values: 0
- rows dropped by support rule: 0
- classes removed by support rule: none
- label map: {'0': 0, '1': 1}
- UCI 94. High-dimensional (57 atts), mid-size.

<!-- appended by prepare_datasets.py -->

Minimum class-support threshold applied: **10 instances**.

## miniboone
- instances: 129596
- attributes: 50
- classes: 2 (source had 2)
- imbalance ratio: 2.55
- rows dropped for missing values: 468
- rows dropped by support rule: 0
- classes removed by support rule: none
- label map: {'background': 0, 'signal': 1}
- UCI 199 (MiniBooNE particle identification), local file. 130,064 events (the UCI count includes the header line); 50 continuous attributes; 468 events with -999 in all attributes treated as missing. Target signal/background.
