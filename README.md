\# Pregnancy Risk Prediction System



\## Overview



The Pregnancy Risk Prediction System is a Flask-based web application that predicts pregnancy risk using maternal health parameters. It uses a Random Forest Classifier trained on a maternal risk dataset and provides health precautions based on the predicted risk level.



The application also displays model evaluation metrics and visualizations to help understand the model's performance.



\---



\## Features



\- Predicts pregnancy risk using a Random Forest Classifier.

\- User-friendly web interface built with Flask.

\- Accepts maternal health parameters as input.

\- Displays the predicted risk level.

\- Shows possible causes for high-risk predictions.

\- Provides health precautions based on the prediction.

\- Displays model evaluation metrics such as:

&#x20; - Accuracy

&#x20; - F1 Score

&#x20; - Recall

&#x20; - Sensitivity

&#x20; - R² Score

\- Displays visualizations including:

&#x20; - Confusion Matrix

&#x20; - ROC Curve

&#x20; - Histogram

&#x20; - Feature Correlation Heatmap

\- Supports PDF report generation for prediction results.



\---



\## Technologies Used



\- Python

\- Flask

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- PDFKit



\---



\## Machine Learning



\*\*Algorithm\*\*

\- Random Forest Classifier



\*\*Feature Scaling\*\*

\- MinMaxScaler



\*\*Validation\*\*

\- Cross Validation



\---



\## Input Parameters



The prediction is based on:



\- Month

\- Weight

\- Blood Pressure

\- Blood Sugar

\- Hemoglobin

\- Age



\---



\## Project Structure



```

Pregnancy\_Risk\_Prediction/

│── app.py

│── maternal\_risk\_500.csv

│── templates/

│    ├── 1\_welcome.html

│    ├── 2\_login.html

│    ├── 3\_input.html

│    └── 4\_result.html

│── static/

│── README.md

```



\---



\## How to Run



1\. Install the required packages.



```

pip install flask pandas numpy scikit-learn matplotlib seaborn pdfkit

```



2\. Run the application.



```

python app.py

```



3\. Open:



```

http://127.0.0.1:5000

```



\---



\## Team Project



This project was developed as a team project.



\### My Contribution



\- Contributed to the Flask web application development.

\- Assisted in integrating the machine learning model.

\- Worked on testing and integrating different project modules.

\- Contributed to the implementation of the prediction workflow.



\---



\## Future Enhancements



\- Improve prediction accuracy using a larger dataset.

\- Store patient history in a database.

\- Deploy the application on a cloud platform.

\- Enhance the user interface and user experience.



\---



\## License



Developed for educational purposes.

