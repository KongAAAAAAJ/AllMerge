## 下载单个场景 仅poses、annotations、calibration数据
python data_pipeline\TruckDrive\download_truckdrive.py --output-dir G:\TruckDrive_Dataset\smoke --scene-ids 28_1 --poses --annotations --calibration --unzip  --remove-zips-after-unzip

## 下载全部场景 仅poses、annotations、calibration数据
python data_pipeline\TruckDrive\download_truckdrive.py --output-dir G:\TruckDrive_Dataset --poses --annotations --calibration --unzip