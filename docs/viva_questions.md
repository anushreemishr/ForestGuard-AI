# ForestGuard AI - Viva Preparation (50 questions)

Answers are written in simple language so you can explain them in your own words. Numbers marked as results come from the actual experiments in `outputs/`.

---

## A. Basic (1-14)

**1. What is forest fire detection?**
Finding out, as early as possible, whether a fire is burning in a forest. In this project it means looking at an image and deciding whether visible fire (flames/glow) is present.

**2. What is Artificial Intelligence, Machine Learning and Deep Learning?**
AI is the broad goal of making computers act intelligently. Machine Learning is a part of AI where the computer learns patterns from data instead of being given fixed rules. Deep Learning is a part of ML that uses neural networks with many layers, which can learn directly from raw data such as image pixels.

**3. What is a neural network?**
A set of connected "neurons" arranged in layers. Each neuron multiplies its inputs by weights, adds them, and applies an activation function. Training adjusts the weights so the network's outputs match the correct labels.

**4. What is a CNN (Convolutional Neural Network)?**
A neural network designed for images. Convolution layers slide small filters over the image to detect local patterns (edges, colours, textures); deeper layers combine them into shapes and objects (flames, trees). Pooling reduces size, and the final layers make the decision.

**5. What is image classification?**
Giving a whole image one label from a fixed set. Here the set is {Fire, No Fire}, so it is binary classification.

**6. What is transfer learning?**
Reusing a model already trained on a huge dataset (ImageNet, 1.2 million images, 1,000 classes) and adapting it to our task. The early layers already know general visual features, so we only need to train a small new head and fine-tune a few layers. This works well with a few thousand images and saves training time.

**7. What is ImageNet?**
A large public image dataset used to pre-train CNNs. We downloaded ImageNet weights for all four architectures from the Keras applications library.

**8. What is an activation function? Why sigmoid at the output?**
It adds non-linearity so the network can learn complex patterns (ReLU, Swish, etc. inside the network). The last layer uses sigmoid, which squeezes the output to 0-1, so it can be read as P(Fire). If P(Fire) ≥ 0.5 we predict Fire.

**9. What is a loss function? Which one did you use?**
It measures how wrong the predictions are. We used binary cross-entropy, the standard loss for two-class problems with a sigmoid output.

**10. What is an optimiser and learning rate?**
The optimiser updates the weights to reduce the loss. We used Adam. The learning rate controls the step size: 1e-3 to train the new head, 1e-5 (100× smaller) while fine-tuning so the pretrained weights are only gently adjusted.

**11. What is an epoch and a batch?**
An epoch is one full pass over the training data. A batch is the small group of images (32 here) processed before each weight update.

**12. What is Streamlit?**
A Python library that turns a Python script into an interactive web app with no HTML/JavaScript. Our dashboard (`app.py`) is built with it.

**13. Which datasets did you use?**
UAVs-FFDB (drone images from Turkey, Mendeley Data, 2024), DeepFire "Dataset for Forest Fire Detection" (varied forest photos, Mendeley Data), and the UCI Algerian Forest Fires weather dataset. All are public and CC BY 4.0.

**14. What are the outputs of your system?**
For an image: Fire / No Fire, confidence, P(Fire), model name and a Grad-CAM heatmap. For weather values: a Low / Moderate / High risk category, the probability that the conditions resemble a recorded fire day, and the contributing factors.

---

## B. Intermediate (15-34)

**15. Which architectures did you compare and why these?**
EfficientNetB0, ResNet50, MobileNetV3-Large and DenseNet121. They cover four different design ideas (compound scaling, residual connections, mobile efficiency, dense connections), all have ImageNet weights in Keras, and all can be trained on a CPU within the deadline.

**16. Which model was selected and why?**
**MobileNetV3Large.** Rule: highest validation fire-recall among models within 1 pp of best validation fire-F1 (test set not used). On validation it reached 97.40% accuracy and 97.58% fire recall. Then, only for reporting, it scored 98.60% accuracy, 98.22% fire recall and 98.60% fire F1 on the independent test set. It is 29.3 MB with 3.00 M parameters, 160 ms per image on CPU.

**17. What is EfficientNet?**
A CNN family that scales depth, width and input resolution together with one "compound coefficient". It uses MBConv blocks (inverted residuals with depthwise convolutions) and squeeze-and-excitation attention. B0 is the smallest version (about 4 million parameters) and gives high accuracy per computation.

**18. What is ResNet?**
Residual Network. It adds "skip connections" that let the input of a block jump over it and be added to the output. This solves the vanishing-gradient problem and allows very deep networks (ResNet50 has 50 layers, about 23.6 million parameters).

**19. What is MobileNet?**
A lightweight CNN for phones and edge devices. It uses depthwise-separable convolutions (much cheaper than normal convolutions). MobileNetV3 adds squeeze-and-excitation and the h-swish activation and was designed with neural architecture search.

**20. What is DenseNet?**
In a dense block every layer receives the feature maps of all earlier layers. This reuses features, needs fewer parameters (DenseNet121 ≈ 7 million) and improves gradient flow.

**21. What is data augmentation? Which augmentations did you use?**
Creating modified copies of training images on the fly so the model sees more variety and overfits less. We used horizontal flip, small rotation (±18°), zoom (±10 %), small shifts (±5 %) and brightness change (±15 %). We avoided hue/colour changes because fire colour is important for the label. Augmentation is applied only to training batches, never to validation or test images.

**22. What is overfitting?**
When a model memorises the training data (including noise) and performs worse on new data. Signs: training accuracy keeps increasing while validation loss rises.

**23. How did you reduce overfitting?**
Transfer learning (few trainable weights at first), dropout 0.3, augmentation, early stopping on validation loss with best-weight restore, a small fine-tuning learning rate, keeping BatchNorm layers frozen during fine-tuning, and a leakage-safe split so overfitting cannot hide.

**24. What is regularisation? What is dropout?**
Regularisation means any technique that discourages an overly complex model. Dropout randomly switches off 30 % of the head's inputs during training, so the model cannot rely on any single feature.

**25. What are EarlyStopping and ModelCheckpoint?**
EarlyStopping stops training when the validation loss has not improved for 2 epochs and restores the best weights. ModelCheckpoint saves the model whenever the validation loss improves, so the best version is always on disk.

**26. What is a confusion matrix?**
A 2×2 table of true vs predicted labels: True Positives (fire correctly detected), True Negatives (no-fire correctly rejected), False Positives (false alarms) and False Negatives (missed fires).

**27. Explain precision, recall and F1-score.**
Precision = TP / (TP + FP): of all images we called Fire, how many really had fire.
Recall = TP / (TP + FN): of all real fire images, how many we caught.
F1 = 2·P·R / (P + R): the harmonic mean, high only when both are high.

**28. What is accuracy and why is it not enough?**
Accuracy = correct predictions / all predictions. With imbalanced data a model can get high accuracy by favouring the majority class, so we also report precision, recall, F1 and ROC-AUC for the Fire class.

**29. What is ROC-AUC?**
The area under the curve of true-positive rate vs false-positive rate across all thresholds. 1.0 is perfect ranking and 0.5 is random guessing. It measures how well the model separates the classes without picking a threshold.

**30. What is Grad-CAM?**
Gradient-weighted Class Activation Mapping. We take the last convolutional layer's feature maps, compute how much each map affects the predicted class score (the gradient), average the gradients into one weight per map, form a weighted sum, apply ReLU and overlay it as a heatmap. Red areas influenced the decision most.

**31. Why did you use Grad-CAM?**
To make the CNN less of a black box. We can check whether the model looks at the flames or at irrelevant parts (for example the sky or a dark background). It increases trust but does not prove correctness.

**32. Why do different architectures need different preprocessing?**
Each model was pre-trained with a specific input scaling. ResNet50 expects BGR images with ImageNet mean subtracted ("caffe" mode), DenseNet121 expects [0,1] scaling then mean/std normalisation ("torch" mode), and EfficientNet / MobileNetV3 contain their own rescaling layer and take raw 0-255 pixels. We store the architecture name in `model_config.json` and always apply that model's own `preprocess_input`.

**33. How did you handle class imbalance?**
The data has about 1.45 fire images per no-fire image. We used class weights (inverse frequency) in the loss so mistakes on the minority No-Fire class count more, and we report per-class metrics.

**34. Why did you use two image datasets?**
UAVs-FFDB (from the paper) is real drone footage, but from one site, with similar backgrounds and staged stick-pile fires. DeepFire adds varied forest scenes from many sources. Combining them gives more variety in lighting, viewpoint and fire appearance, and we report test results for each source separately.

---

## C. Advanced (35-50)

**35. How did you prevent data leakage?**
(1) Split the original images before any augmentation. (2) The drone recorded at 3 frames/second, so neighbouring frames are almost identical. We verified that the evening subsets are stored in flight order and cut them into 10-second chunks; each chunk is one group. (3) For the other images we grouped visually near-identical images with average-linkage clustering of ImageNet embeddings. (4) Byte-identical files (14 found) are forced into the same group. (5) A stratified group split assigns each group wholly to train, validation or test. Automated tests confirm that no group or identical file appears in two splits.

**36. Why is random splitting dangerous for video/drone frames?**
If frame 100 is in training and frame 101 in testing, the model is basically tested on an image it has already seen. Accuracy then looks much higher than it would be on a new forest. Group splitting gives a more honest estimate.

**37. How did you select the best model without using the test set?**
We used validation metrics only: among the models within 1 percentage point of the best validation fire-F1, pick the one with the highest validation fire recall, and break ties by faster inference. The test set was used once, after selection, to report the final numbers.

**38. Why can test accuracy differ from training accuracy?**
Training accuracy is measured on images the model learned from (and with augmentation active), so it is usually higher. Test images are new, may differ in lighting or scene, and the model may have memorised details. A small gap means good generalisation; a big gap means overfitting.

**39. Why is fire-class recall important?**
A missed fire (false negative) can let a fire grow unchecked, which is far more costly than a false alarm that a human can quickly verify. So we watch recall on the Fire class and used it in model selection.

**40. What is the 90 % target result?**
The target was ≥ 90 % accuracy on an independent test set. The selected MobileNetV3Large achieved **98.60%** on 1575 held-out test images (14 missed fires, 8 false alarm(s)). All 3 candidates scored between 96.19% and 98.60%. If the score is very high, be ready to explain why: the UAVs-FFDB scenes are very uniform (one site, staged fires), and DeepFire fire images are usually obvious. Cross-dataset check - Result: trained on DeepFire: 98.90% on its own test images vs 89.35% on UAVs-FFDB; trained on UAVs-FFDB: 100.00% on its own test images vs 72.32% on DeepFire. Accuracy drops clearly on a dataset the model has never seen, so the main test score is valid for images similar to these two datasets, not a guarantee for every real forest camera.

**41. How does the environmental risk model work?**
We trained Logistic Regression, Decision Tree, Random Forest and Gradient Boosting on the UCI Algerian Forest Fires data (244 days, label = fire occurred or not). Inputs pass through a pipeline (median imputer, standard scaler) and the model outputs the probability that the conditions resemble a recorded fire day. The probability is mapped to Low (< 33 %), Moderate (33-66 %) or High (≥ 66 %). Model choice is made by 5-fold cross-validation on the training split.

**42. What are your risk model results?**
Basic weather (4 inputs): Gradient Boosting, test accuracy 85.25%, F1 86.96% (most important: Rain (0.50), Temperature (0.32), RH (0.15)). Weather + FWI (10 inputs): Random Forest, test accuracy 98.36%, F1 98.55% (most important: FFMC (0.33), ISI (0.28), FWI (0.19)). The test split has only 61 days, so each test day changes accuracy by about 1.6 points.

**43. What are FFMC, DMC, DC, ISI, BUI and FWI?**
Components of the Canadian Fire Weather Index system. FFMC = dryness of fine surface fuel (litter), DMC = dryness of loosely compacted organic layers, DC = deep, long-term drought. ISI = expected rate of fire spread (FFMC + wind), BUI = total fuel available (DMC + DC), FWI = overall fire intensity index. They are computed from several days of weather and are strong predictors of fire.

**44. What are the limitations of your datasets?**
UAVs-FFDB comes from one location with controlled fires, and some "fire incident" frames show stick piles before ignition (label noise). DeepFire images were collected through web searches, so their quality and source are mixed. The risk data cover only 244 days in Algeria in one summer, so the model may not transfer to Indian forests without local data. None of the image datasets has smoke-only images, thermal images or night-time real wildfires.

**45. Can this system predict fire spread?**
No. The image module only detects visible fire in a single image. The risk module estimates whether conditions are fire-conducive. Predicting spread needs terrain, fuel maps, wind fields and physics or simulation models, which are future work.

**46. What is the difference between detection and prediction?**
Detection answers "is there a fire now in this image?". Prediction or risk assessment answers "how likely are conditions to support a fire?". They use different data (images vs weather) and are separate models in our system.

**47. How can satellite imagery be integrated in the future?**
Use satellite hotspot products (NASA FIRMS: MODIS/VIIRS) as an extra alert source, train a CNN or segmentation model on Sentinel-2 / Landsat burned-area or smoke imagery, and combine satellite-derived vegetation dryness (NDVI, NDMI) with weather to improve the risk model.

**48. How could the system be deployed in real forests?**
Put cameras on watch-towers or drones. Run a lightweight model (MobileNetV3, quantised with TensorFlow Lite) on an edge device. Send alerts (SMS / app) with the image and Grad-CAM to a control room for human confirmation. Feed the risk module automatically from a weather API or local weather stations, and retrain regularly with local images.

**49. Why did you not just report your validation accuracy?**
The validation set was used for early stopping and model selection, so it has slightly influenced the model. The independent test set was never used for any decision, so it gives the unbiased estimate.

**50. What would you improve with more time?**
More diverse wildfire data (smoke, night, thermal), cross-dataset testing (train on one source, test on another), threshold tuning on validation data for higher fire recall, object detection to localise flames, probability calibration for the risk model, and a field trial with drone video.

**51. Your model scores almost 100 % on the test set. Does it work on everything that looks like fire?**
No, and we measured this. On DSX, a separate challenge set of 500 images with sunsets, glowing clouds, lamps and small fires, the models trained only on UAVs-FFDB + DeepFire scored about 60 % and called about half of the look-alikes Fire. They had learned the shortcut "bright orange glow = fire", because the training data contained no fire-coloured scenes without fire. We added 4,827 images from the DS dataset, mainly sunsets, sunrises and glowing clouds labelled No Fire, plus the same number of fire images, removed 207 images that were near-copies of DSX images, and retrained. DSX accuracy rose to about 90 % (results table in the README). DSX was never used for training or selection, so this is an honest estimate. The sunlit-forest case needed more work (question 53).

**52. Why is ResNet50 missing from the final model comparison?**
After the hard negatives were added (more than twice as many images as the original 3,543), fine-tuning ResNet50 ran out of the 4 GB memory of the laptop GPU (RTX 2050) every time, even with a smaller batch and with XLA compilation switched off. Rather than compare it at a different setting or on old data, we left it out and selected the final model among the other three, which were all trained the same way. On the original smaller dataset ResNet50 scored about the same as the others, so this does not change the conclusions.

**53. A photo of sunlight shining through a forest was called "Fire". How did you fix it?**
First we looked at Grad-CAM: the model was looking at the bright yellow sun, not at flames. With the baseline model the photo had P(fire) = 0.97. We tried four steps, retraining each time and keeping the photo out of training so it stayed a fair check. (1) DS hard negatives chosen by file name (sunsets, sunrises) and (2) hard-negative mining, where the trained model scored 12,668 unused DS no-fire images and we added the ones it got wrong, cut the false alarms on DSX a lot, but the photo was still "Fire". (3) A synthetic sun glare painted on training images of both classes helped only a little. The real reason was missing data: almost no training image showed sun through trees. (4) Adding 961 real sunlit-forest photos from Wikimedia Commons (plus 200 wildfire photos so "Commons photo" is not a shortcut) brought it to 0.49, which is No Fire. Lesson: a model only learns what its data shows, so the fix for a blind spot is data of that kind.

**54. Did fixing the false alarms make anything worse?**
Yes. On DSX, false alarms fell, but missed fires rose, because a model that is stricter about bright yellow light also doubts some small or faint real fires (step-by-step table in the README). For a fire alarm, a missed fire is usually worse than a false alarm, so this is a real trade-off and not a free improvement. Options: lower the decision threshold, chosen on validation data, to get recall back, or keep the model and let a human confirm alarms. We also noted that EfficientNetB0 gives the sunlit photo a much lower fire probability, but we kept the model chosen by our validation rule, because picking a model after looking at a test photo would make the test result dishonest.