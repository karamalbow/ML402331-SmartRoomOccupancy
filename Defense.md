# Practice together | تدريب للمناقشة
Proposed only. Karam could verify data, splitting, regression and replay. Ahmad could verify tuning, evaluation and dashboard. Swap roles in rehearsal. Both should reproduce the run and edit the report with actual work done.
تقسيم مقترح بس. كرم ممكن يراجع البيانات والتقسيم والانحدار وإعادة التشغيل، وأحمد يراجع الضبط والتقييم والواجهة. بدّلوا الأدوار بالتمرين وسجّلوا شو عمل كل واحد فعلياً.

1. What reaches the model? Fifteen readings. The timestamp orders the row, the manual count checks it, and the supplied slope has uncertain timing.
شو بفوت عالنموذج؟ خمسطعش قراءة. الوقت للترتيب والعدد اليدوي للتقييم. شلنا الميل لأنه مش واضح إذا بستخدم قراءات جاية.
2. Why separate months? Neighboring measurements resemble each other. A shuffled split can put nearly identical moments on both sides. The scaler learns only from each training block.
ليش فصلنا الأشهر؟ القراءات اللي ورا بعض بتتشابه. الخلط ممكن يسهّل الامتحان. المتوسط والانحراف بنحسبهم من التدريب بكل طيّة.
3. Ridge shrinks weights with squared magnitude. Lasso can set weights to zero. Regression can output 1.6 people. Logistic classification selects a discrete class.
ريدج بصغّر المعاملات ولاسو ممكن يصفّر بعضها. الانحدار ممكن يطلع شخص وفاصلة ستة، والتصنيف بختار فئة.
4. Trace a confusion matrix row. Recall is diagonal over row total. Precision uses the column. Macro F1 averages the supported classes equally. No January evidence for one person.
اقرأ صف من المصفوفة. الاسترجاع هو الصح على مجموع الصف والدقّة للفئة على مجموع العمود. ما عنا مثال لشخص واحد بشهر واحد.
5. Forests average randomized trees. Boosting corrects earlier errors in sequence. A large SVM C penalizes violations more. RBF allows curved boundaries.
الغابة بتجمع أشجار مختلفة والتعزيز بتعلّم من أخطاء المراحل السابقة. لما نكبّر سي منشدّد عقوبة الخطأ. النواة الشعاعية بتسمح بحدود منحنية.
6. K-means minimizes within-group distances. DBSCAN marks sparse points. Neither proves a fault. Predict one failure after changing lighting without moving people.
التجميع بقرّب القراءات المتشابهة. النقطة المعزولة مش دليل عطل. جرّب تغيّر الإضاءة مع ثبات عدد الناس واشرح النتيجة.
7. Walk through stream.load, the purge mask, Pipeline, GridSearchCV, and the playback cursor. Explain every argument before submitting. Demonstrate a mistake and explain what new data would test it.
امشوا سطر سطر من قراءة الملف لحد حركة المؤشّر. اشرحوا كل خيار وفرجوا مثال غلط وشو لازم نجمع عشان نفحصه.
