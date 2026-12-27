"""User-facing text in English and French.

Wording rules: PinkScan is a research prototype. It gives a model score, not a
diagnosis or a risk level, and every statement about data handling must match
what the code does.
"""

LANGUAGES = {"en": "English", "fr": "Français"}
DEFAULT_LANGUAGE = "en"

STRINGS: dict[str, dict[str, str]] = {
    # Navigation and shell
    "nav_home": {"en": "Overview", "fr": "Présentation"},
    "nav_analyze": {"en": "Try the model", "fr": "Essayer le modèle"},
    "nav_performance": {"en": "Model performance", "fr": "Performances du modèle"},
    "nav_about": {"en": "About", "fr": "À propos"},
    "theme_dark": {"en": "Dark", "fr": "Sombre"},
    "theme_light": {"en": "Light", "fr": "Clair"},
    # Overview
    "home_title": {
        "en": "Breast ultrasound: benign or malignant?",
        "fr": "Échographie mammaire : bénin ou malin ?",
    },
    "home_lead": {
        "en": "PinkScan scores an image and maps the regions behind the score.",
        "fr": "PinkScan donne un score à l'image et montre les régions qui l'expliquent.",
    },
    "home_scan_alt": {
        "en": "Breast ultrasound image and its Grad-CAM map",
        "fr": "Échographie mammaire et sa carte Grad-CAM",
    },
    "home_results_title": {
        "en": "Results on {n} test images",
        "fr": "Résultats sur {n} images de test",
    },
    "home_dots_malignant": {
        "en": "{n} of {total} malignant images",
        "fr": "{n} images malignes sur {total}",
    },
    "home_dots_benign": {
        "en": "{n} of {total} benign images",
        "fr": "{n} images bénignes sur {total}",
    },
    "home_features_title": {
        "en": "In the app",
        "fr": "Dans l'application",
    },
    "feature_evidence": {
        "en": "Evidence for each class",
        "fr": "Indices pour chaque classe",
    },
    "feature_threshold": {
        "en": "Adjustable threshold",
        "fr": "Seuil réglable",
    },
    "feature_fade": {
        "en": "Heatmap strength",
        "fr": "Intensité de la carte",
    },
    "feature_report": {
        "en": "PDF export",
        "fr": "Export PDF",
    },
    "feature_log": {
        "en": "Session log",
        "fr": "Journal de session",
    },
    "home_cta": {"en": "Try the model", "fr": "Essayer le modèle"},
    "home_cta_performance": {
        "en": "Test results",
        "fr": "Résultats de test",
    },
    # Metrics
    "sensitivity": {"en": "Sensitivity", "fr": "Sensibilité"},
    "specificity": {"en": "Specificity", "fr": "Spécificité"},
    "ppv": {"en": "Positive predictive value", "fr": "Valeur prédictive positive"},
    "npv": {"en": "Negative predictive value", "fr": "Valeur prédictive négative"},
    "auc": {"en": "ROC AUC", "fr": "AUC ROC"},
    "sensitivity_help": {
        "en": "Share of malignant test images the model classified as malignant.",
        "fr": "Part des images malignes du test classées malignes par le modèle.",
    },
    "specificity_help": {
        "en": "Share of benign test images the model classified as benign.",
        "fr": "Part des images bénignes du test classées bénignes par le modèle.",
    },
    "auc_help": {
        "en": "Threshold-independent ranking quality; the interval resamples lesion groups.",
        "fr": "Qualité de classement indépendante du seuil ; l'intervalle rééchantillonne "
        "les groupes de lésions.",
    },
    "ci": {"en": "95% CI {low} to {high}", "fr": "IC 95 % {low} à {high}"},
    # Analyze page
    "analyze_title": {"en": "Try the model", "fr": "Essayer le modèle"},
    "run_model": {"en": "Run the model", "fr": "Lancer le modèle"},
    "new_analysis": {"en": "New analysis", "fr": "Nouvelle analyse"},
    "colorbar_label": {"en": "Effect on the score", "fr": "Effet sur le score"},
    "result_label": {"en": "Dataset label", "fr": "Étiquette du jeu de données"},
    "colorbar_low": {"en": "Low", "fr": "Faible"},
    "colorbar_high": {"en": "High", "fr": "Forte"},
    "source_label": {"en": "Image source", "fr": "Source de l'image"},
    "source_sample": {"en": "Sample image", "fr": "Image exemple"},
    "source_upload": {"en": "Upload an image", "fr": "Importer une image"},
    "upload_label": {
        "en": "PNG or JPEG, up to 10 MB",
        "fr": "PNG ou JPEG, 10 Mo max.",
    },
    "upload_note": {
        "en": "Breast ultrasound only. Do not upload anything that identifies a person.",
        "fr": "Échographies mammaires uniquement. N'importez rien qui identifie une personne.",
    },
    "error_not_an_image": {
        "en": "This file could not be read as an image. Use a PNG or JPEG.",
        "fr": "Ce fichier n'a pas pu être lu comme une image. Utilisez un PNG ou un JPEG.",
    },
    "error_too_large": {
        "en": "This file is larger than 10 MB.",
        "fr": "Ce fichier dépasse 10 Mo.",
    },
    "error_too_small": {
        "en": "This image is too small (minimum 64 × 64 pixels).",
        "fr": "Cette image est trop petite (minimum 64 × 64 pixels).",
    },
    "image_original": {"en": "Image", "fr": "Image"},
    "image_gradcam": {"en": "Grad-CAM", "fr": "Grad-CAM"},
    "gradcam_empty": {
        "en": "No region raised the score for this class.",
        "fr": "Aucune région n'a augmenté le score pour cette classe.",
    },
    "evidence_label": {
        "en": "Evidence for",
        "fr": "Indices pour",
    },
    "strength_label": {
        "en": "Heatmap strength",
        "fr": "Intensité de la carte",
    },
    "strip_title": {
        "en": "Score among the {n} test images",
        "fr": "Score parmi les {n} images de test",
    },
    "strip_marker": {
        "en": "This image {score}",
        "fr": "Cette image {score}",
    },
    "result_class": {"en": "Classified as", "fr": "Classé comme"},
    "result_score": {"en": "Model score", "fr": "Score du modèle"},
    "result_threshold": {"en": "Operating threshold", "fr": "Seuil de décision"},
    "result_context": {
        "en": "The score is not a probability of cancer.",
        "fr": "Le score n'est pas une probabilité de cancer.",
    },
    "result_label_match": {
        "en": "{label} (correct)",
        "fr": "{label} (correct)",
    },
    "result_label_mismatch": {
        "en": "{label} (model wrong)",
        "fr": "{label} (modèle en erreur)",
    },
    "class_benign": {"en": "benign", "fr": "bénin"},
    "class_malignant": {"en": "malignant", "fr": "malin"},
    "download_pdf": {
        "en": "Download PDF",
        "fr": "Télécharger le PDF",
    },
    "history_title": {
        "en": "This session",
        "fr": "Cette session",
    },
    "history_clear": {"en": "Clear", "fr": "Effacer"},
    "history_download": {
        "en": "Download CSV",
        "fr": "Télécharger le CSV",
    },
    "col_time": {"en": "Time", "fr": "Heure"},
    "col_image": {"en": "Image", "fr": "Image"},
    "col_score": {"en": "Score", "fr": "Score"},
    "col_output": {"en": "Classified as", "fr": "Classé comme"},
    # Performance page
    "perf_title": {"en": "Model performance", "fr": "Performances du modèle"},
    "explore_title": {
        "en": "Move the threshold",
        "fr": "Déplacer le seuil",
    },
    "explore_slider": {
        "en": "Threshold",
        "fr": "Seuil",
    },
    "explore_missed": {
        "en": "Malignant missed, of {total}",
        "fr": "Malignes manquées, sur {total}",
    },
    "explore_flagged": {
        "en": "Benign wrongly flagged, of {total}",
        "fr": "Bénignes signalées à tort, sur {total}",
    },
    "perf_data_title": {
        "en": "How the {n} images are split",
        "fr": "Répartition des {n} images",
    },
    "split_train": {"en": "Train", "fr": "Entraînement"},
    "split_validation": {"en": "Validation", "fr": "Validation"},
    "split_test": {"en": "Test", "fr": "Test"},
    "col_split": {"en": "Split", "fr": "Ensemble"},
    "col_images": {"en": "Images (benign / malignant)", "fr": "Images (bénignes / malignes)"},
    "col_groups": {"en": "Lesion groups", "fr": "Groupes de lésions"},
    "perf_threshold_title": {"en": "Operating threshold", "fr": "Seuil de décision"},
    "perf_test_title": {
        "en": "{n} test images",
        "fr": "{n} images de test",
    },
    "min_sensitivity": {"en": "Required sensitivity", "fr": "Sensibilité exigée"},
    "val_sensitivity": {"en": "Validation sensitivity", "fr": "Sensibilité en validation"},
    "val_specificity": {"en": "Validation specificity", "fr": "Spécificité en validation"},
    "confusion_title": {"en": "Confusion matrix", "fr": "Matrice de confusion"},
    "roc_title": {"en": "ROC curve", "fr": "Courbe ROC"},
    "roc_operating_point": {"en": "Operating point", "fr": "Point de fonctionnement"},
    "true_label": {"en": "Dataset label", "fr": "Étiquette du jeu de données"},
    "predicted_label": {"en": "Model output", "fr": "Sortie du modèle"},
    "fpr": {"en": "1 − specificity", "fr": "1 − spécificité"},
    "tpr": {"en": "Sensitivity", "fr": "Sensibilité"},
    "history_chart_title": {"en": "Training curves", "fr": "Courbes d'entraînement"},
    "finetune": {
        "en": "Fine-tuning",
        "fr": "Affinage",
    },
    "epoch": {"en": "Epoch", "fr": "Époque"},
    "limitations_title": {"en": "Limitations", "fr": "Limites"},
    "limitations_body": {
        "en": "Small test set: A few points of difference are noise.\n"
        "Possible leakage: Near-identical frames stay in one split, but without patient "
        "IDs two views of one lesion can still sit in different ones. {above} test images "
        "closely resemble a training image.\n"
        "One hospital: On 1,875 images from Brazil, the ROC AUC drops to 0.70.\n"
        "Marks on the images: The model may rely on calipers or text burned in by the "
        "scanner.\n"
        "Benign or malignant only: The model has never seen an image without a lesion.",
        "fr": "Petit jeu de test: Quelques points d'écart relèvent du bruit.\n"
        "Fuite possible: Les images quasi identiques restent ensemble, mais sans identifiants "
        "patients deux vues d'une même lésion peuvent être séparées. {above} images de test "
        "ressemblent fortement à une image d'entraînement.\n"
        "Un seul hôpital: Sur 1 875 images du Brésil, l'AUC ROC baisse à 0,70.\n"
        "Marques sur les images: Le modèle peut s'appuyer sur les calipers ou le texte "
        "incrustés par l'échographe.\n"
        "Bénin ou malin seulement: Le modèle n'a jamais vu d'image sans lésion.",
    },
    # About page
    "about_title": {
        "en": "About",
        "fr": "À propos",
    },
    "about_body": {
        "en": "Made by Oumayma Nasslahsen.",
        "fr": "Réalisé par Oumayma Nasslahsen.",
    },
    "about_privacy_title": {
        "en": "Your images",
        "fr": "Vos images",
    },
    "about_privacy_body": {
        "en": "On your computer: Nothing leaves it, and nothing is written to disk.\n"
        "On a hosted copy: The image is sent to that server. Do not upload anything "
        "that identifies a person.",
        "fr": "Sur votre ordinateur: Rien n'en sort et rien n'est écrit sur le disque.\n"
        "Sur une version hébergée: L'image est envoyée à ce serveur. N'importez rien "
        "qui permette d'identifier une personne.",
    },
    "about_stack_title": {
        "en": "Built with",
        "fr": "Outils",
    },
    "about_data_title": {
        "en": "Data",
        "fr": "Données",
    },
    "about_curated_body": {
        "en": "By {curators} {license}. [doi:{doi}]({url})",
        "fr": "Par {curators} {license}. [doi:{doi}]({url})",
    },
    "about_busi_body": {
        "en": "The source images, by Al-Dhabyani et al. (2020). [Paper]({url})",
        "fr": "Les images d'origine, par Al-Dhabyani et al. (2020). [Article]({url})",
    },
    "about_references_title": {"en": "References", "fr": "Références"},
    # Static website (scripts/build_site.py), where the model runs in the browser
    "web_upload_note": {
        "en": "Breast ultrasound only. Your image stays on your device.",
        "fr": "Échographies mammaires uniquement. Votre image reste sur votre appareil.",
    },
    "web_privacy_body": {
        "en": "On your device: The model runs in your browser. Your image is never sent anywhere.\n"
        "Nothing is kept: Closing the page erases the images and the results.",
        "fr": "Sur votre appareil: Le modèle tourne dans votre navigateur. Votre image n'est "
        "envoyée nulle part.\n"
        "Rien n'est conservé: Fermer la page efface les images et les résultats.",
    },
    "web_menu": {"en": "Menu", "fr": "Menu"},
    "web_running": {"en": "Running the model", "fr": "Calcul en cours"},
    "web_failed": {
        "en": "The model could not run in this browser. Try a recent Chrome, Edge, Firefox or "
        "Safari.",
        "fr": "Le modèle n'a pas pu tourner dans ce navigateur. Essayez une version récente de "
        "Chrome, Edge, Firefox ou Safari.",
    },
    # PDF (Latin-1 only: the built-in PDF fonts cannot encode other characters)
    "pdf_title": {
        "en": "PinkScan research prototype: model output",
        "fr": "Prototype de recherche PinkScan : resultat du modele",
    },
    "pdf_disclaimer": {
        "en": "NOT A MEDICAL REPORT. PinkScan is a research prototype, not a medical device. "
        "This document shows the output of a machine-learning model for research and "
        "teaching only. It is not a diagnosis and must not be used for any clinical decision.",
        "fr": "CECI N'EST PAS UN COMPTE RENDU MEDICAL. PinkScan est un prototype de recherche, "
        "pas un dispositif medical. Ce document montre le resultat d'un modele "
        "d'apprentissage automatique, a des fins de recherche et d'enseignement uniquement. "
        "Ce n'est pas un diagnostic et il ne doit servir a aucune decision clinique.",
    },
    "pdf_image": {"en": "Image", "fr": "Image"},
    "pdf_generated": {"en": "Generated", "fr": "Genere le"},
    "pdf_model": {"en": "Model", "fr": "Modele"},
    "pdf_test_performance": {
        "en": "Test-set performance at this threshold: sensitivity {sens}, specificity {spec}, "
        "ROC AUC {auc} ({n} images).",
        "fr": "Performances sur le jeu de test a ce seuil : sensibilite {sens}, specificite "
        "{spec}, AUC ROC {auc} ({n} images).",
    },
    "pdf_gradcam_note": {
        "en": "Grad-CAM (right) marks regions that raised the score for the predicted class. "
        "It is a coarse attribution, not a lesion outline.",
        "fr": "Grad-CAM (a droite) indique les regions ayant augmente le score de la classe "
        "predite. C'est une attribution grossiere, pas un contour de lesion.",
    },
}


def translate(key: str, lang: str, **values) -> str:
    """Return the text for ``key`` in ``lang``, formatted with ``values``."""
    text = STRINGS[key][lang]
    return text.format(**values) if values else text
