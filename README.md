**Samrat Baral**  
MSCS 634 – Advanced Big Data and Data Mining  
University of the Cumberlands  

---

## 🧠 Purpose of the Lab
This lab explores how **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** classifiers perform on the **Wine Dataset** using `scikit-learn`.  
The objective is to understand how parameter tuning—specifically the number of neighbors (`k`) in KNN and the neighborhood radius in RNN—affects classification accuracy.

---

## ⚙️ Implementation Summary
- Loaded and preprocessed the Wine Dataset (13 chemical features across 3 classes).  
- Applied **feature scaling** to standardize inputs.  
- Trained and evaluated KNN models with `k = [1, 5, 11, 15, 21]`.  
- Trained and evaluated RNN models with `radius = [350, 400, 450, 500, 550, 600]`.  
- Visualized accuracy trends using Matplotlib.  

---

## 📊 Key Findings
- **KNN Accuracy Trend:** Stable performance, peaking around moderate k-values (typically `k=5` to `k=11`).  
- **RNN Accuracy Trend:** More variable due to sensitivity to data density and the radius parameter.  
- **Performance Insight:** KNN performed slightly better overall in this dataset, offering consistent accuracy with minimal tuning.  
  RNN may excel in datasets with **non-uniform sample distribution**, but requires more parameter fine-tuning.  

---

## 💡 Observations
- KNN benefits from balanced data and uniform feature scaling.  
- RNN can adapt to varying data densities but is computationally heavier.  
- Optimal parameter selection should balance **bias vs. variance**—small k/radius values risk overfitting, while large ones may underfit.

---

## 🧩 Challenges & Decisions
- The RNN model occasionally encountered “outlier” classification issues when radius values were too small.  
- Chose large radius values (350–600) to ensure all test samples found valid neighbors.  
- Scaling was essential; unscaled data significantly reduced accuracy for both models.

---

## ✅ Conclusion
Both KNN and RNN are effective non-parametric classifiers, but their success depends on parameter calibration.  
KNN provided smoother accuracy trends and was easier to optimize, while RNN offered flexibility for variable data densities.  
This lab reinforced the importance of **parameter sensitivity analysis** and **data scaling** in distance-based classification models.
