from logging_config import logger

language_dict:dict = {
  "BOT_ANSWER_ON_ERROR": {
    "english": "Sorry, I couldn't answer your query. I have notified the customer support team. They will be in touch with you soon.",
    "mandarin": "对不起，我无法回答您的问题。我已通知客户支持团队，他们将尽快与您联系。",
    "spanish": "Lo siento, no pude responder a su consulta. He notificado al equipo de soporte al cliente. Se pondrán en contacto con usted pronto.",
    "french": "Désolé, je n'ai pas pu répondre à votre demande. J'ai informé l'équipe du support client. Ils vous contacteront bientôt.",
    "russian": "Извините, я не смог ответить на ваш запрос. Я уведомил команду поддержки клиентов. Они скоро свяжутся с вами.",
    "japanese": "申し訳ありませんが、ご質問にお答えできませんでした。カスタマーサポートチームに通知しました。近日中にご連絡いたします。",
    "german": "Entschuldigung, ich konnte Ihre Anfrage nicht beantworten. Ich habe das Kundensupport-Team benachrichtigt. Sie werden sich bald mit Ihnen in Verbindung setzen.",
    "korean": "죄송합니다. 질문에 답변하지 못했습니다. 고객 지원팀에 알렸으며 곧 연락드릴 것입니다.",
    "italian": "Mi dispiace, non sono riuscito a rispondere alla tua richiesta. Ho avvisato il team di assistenza clienti. Ti contatteranno presto.",
    "bengali": "দুঃখিত, আমি আপনার প্রশ্নের উত্তর দিতে পারিনি। আমি গ্রাহক সহায়তা দলকে জানিয়েছি। তারা শীঘ্রই আপনার সাথে যোগাযোগ করবে।",
    "dutch": "Sorry, ik kon uw vraag niet beantwoorden. Ik heb het ondersteuningsteam op de hoogte gebracht. Zij nemen binnenkort contact met u op."
  },
  "NOTIFICATION_MESSAGE_ON_ERROR": {
    "english": "Please help the customer with the query, the bot is having some problem to answer.",
    "mandarin": "请协助客户处理该问题，机器人目前无法回答。",
    "spanish": "Por favor, ayude al cliente con la consulta, el bot tiene algún problema para responder.",
    "french": "Veuillez aider le client avec la demande, le bot rencontre un problème pour répondre.",
    "russian": "Пожалуйста, помогите клиенту с запросом, у бота возникли проблемы с ответом.",
    "japanese": "お客様のご質問に対応してください。ボットが回答に問題を抱えています。",
    "german": "Bitte helfen Sie dem Kunden bei der Anfrage, der Bot hat ein Problem mit der Antwort.",
    "korean": "고객의 문의에 도와주세요. 봇이 응답에 문제가 있습니다.",
    "italian": "Per favore, aiuta il cliente con la richiesta, il bot ha riscontrato un problema nel rispondere.",
    "bengali": "অনুগ্রহ করে গ্রাহককে প্রশ্নে সহায়তা করুন, বটটির উত্তর দিতে সমস্যা হচ্ছে।",
    "dutch": "Help de klant alstublieft met de vraag, de bot heeft moeite met antwoorden."
  },
  "upload_and_train_data_success_message": {
    "english": "Data upload and train task initiated",
    "mandarin": "数据上传和训练任务已启动",
    "spanish": "Carga de datos y tarea de entrenamiento iniciada",
    "french": "Téléchargement des données et tâche d'entraînement lancés",
    "russian": "Загрузка данных и задача обучения инициированы",
    "japanese": "データのアップロードとトレーニングタスクが開始されました",
    "german": "Daten-Upload und Training gestartet",
    "korean": "데이터 업로드 및 학습 작업 시작됨",
    "italian": "Caricamento dei dati e attività di addestramento avviati",
    "bengali": "ডেটা আপলোড এবং প্রশিক্ষণ কাজ শুরু হয়েছে",
    "dutch": "Gegevensupload en trainingstaak gestart"
  },
  "upload_faq_data_success_message": {
    "english": "FAQ Data upload task initiated",
    "mandarin": "FAQ数据上传任务已启动",
    "spanish": "Tarea de carga de datos de FAQ iniciada",
    "french": "Tâche de téléchargement des données FAQ lancée",
    "russian": "Задача загрузки данных FAQ инициирована",
    "japanese": "FAQデータのアップロードタスクが開始されました",
    "german": "FAQ-Daten-Upload gestartet",
    "korean": "FAQ 데이터 업로드 작업 시작됨",
    "italian": "Attività di caricamento dei dati FAQ avviata",
    "bengali": "FAQ ডেটা আপলোড কাজ শুরু হয়েছে",
    "dutch": "FAQ-gegevensuploadtaak gestart"
  },
  "upload_faq_success_message": {
    "english": "FAQ data uploaded successfully",
    "mandarin": "FAQ数据上传成功",
    "spanish": "Datos de FAQ cargados con éxito",
    "french": "Données FAQ téléchargées avec succès",
    "russian": "Данные FAQ успешно загружены",
    "japanese": "FAQデータが正常にアップロードされました",
    "german": "FAQ-Daten erfolgreich hochgeladen",
    "korean": "FAQ 데이터가 성공적으로 업로드됨",
    "italian": "Dati FAQ caricati con successo",
    "bengali": "FAQ ডেটা সফলভাবে আপলোড হয়েছে",
    "dutch": "FAQ-gegevens succesvol geüpload"
  },
  "update_faq_data_success_message": {
    "english": "FAQ data updated successfully",
    "mandarin": "FAQ数据更新成功",
    "spanish": "Datos de FAQ actualizados con éxito",
    "french": "Données FAQ mises à jour avec succès",
    "russian": "Данные FAQ успешно обновлены",
    "japanese": "FAQデータが正常に更新されました",
    "german": "FAQ-Daten erfolgreich aktualisiert",
    "korean": "FAQ 데이터가 성공적으로 업데이트됨",
    "italian": "Dati FAQ aggiornati con successo",
    "bengali": "FAQ ডেটা সফলভাবে আপডেট হয়েছে",
    "dutch": "FAQ-gegevens succesvol bijgewerkt"
  },
  "delete_faq_data_success_message": {
    "english": "FAQ data deleted successfully",
    "mandarin": "FAQ数据删除成功",
    "spanish": "Datos de FAQ eliminados con éxito",
    "french": "Données FAQ supprimées avec succès",
    "russian": "Данные FAQ успешно удалены",
    "japanese": "FAQデータが正常に削除されました",
    "german": "FAQ-Daten erfolgreich gelöscht",
    "korean": "FAQ 데이터가 성공적으로 삭제됨",
    "italian": "Dati FAQ eliminati con successo",
    "bengali": "FAQ ডেটা সফলভাবে মুছে ফেলা হয়েছে",
    "dutch": "FAQ-gegevens succesvol verwijderd"
  },
"delete_faq_data_failure_message": {
  "english": "Failed to delete FAQs",
  "mandarin": "删除FAQ失败",
  "spanish": "No se pudieron eliminar las FAQs",
  "french": "Échec de la suppression des FAQs",
  "russian": "Не удалось удалить FAQ",
  "japanese": "FAQの削除に失敗しました",
  "german": "Löschen der FAQs fehlgeschlagen",
  "korean": "FAQ 삭제 실패",
  "italian": "Eliminazione delle FAQ non riuscita",
  "bengali": "FAQ মুছে ফেলা ব্যর্থ হয়েছে",
  "dutch": "Verwijderen van FAQs mislukt"
},
  "train_faq_recommender_success_message": {
    "english": "FAQ Recommender training initiated",
    "mandarin": "FAQ推荐器训练已启动",
    "spanish": "Entrenamiento del recomendador de FAQ iniciado",
    "french": "Entraînement du recommandateur FAQ lancé",
    "russian": "Обучение рекомендателя FAQ инициировано",
    "japanese": "FAQレコメンダーのトレーニングが開始されました",
    "german": "Training des FAQ-Empfehlungssystems gestartet",
    "korean": "FAQ 추천기 학습 시작됨",
    "italian": "Addestramento del raccomandatore FAQ avviato",
    "bengali": "FAQ সুপারিশকারী প্রশিক্ষণ শুরু হয়েছে",
    "dutch": "Training van FAQ-aanbeveler gestart"
  },
  "delete_chatbot_success_message": {
    "english": "Bot deletion started",
    "mandarin": "机器人删除已开始",
    "spanish": "Eliminación del bot iniciada",
    "french": "Suppression du bot commencée",
    "russian": "Удаление бота начато",
    "japanese": "ボットの削除が開始されました",
    "german": "Bot-Löschung gestartet",
    "korean": "봇 삭제 시작됨",
    "italian": "Eliminazione del bot avviata",
    "bengali": "বট মুছে ফেলার প্রক্রিয়া শুরু হয়েছে",
    "dutch": "Verwijdering van de bot gestart"
  },
  "training_status_error_message": {
    "english": "Model training status not found",
    "mandarin": "未找到模型训练状态",
    "spanish": "Estado de entrenamiento del modelo no encontrado",
    "french": "Statut d'entraînement du modèle introuvable",
    "russian": "Статус обучения модели не найден",
    "japanese": "モデルのトレーニングステータスが見つかりません",
    "german": "Modell-Trainingsstatus nicht gefunden",
    "korean": "모델 학습 상태를 찾을 수 없음",
    "italian": "Stato dell'addestramento del modello non trovato",
    "bengali": "মডেল প্রশিক্ষণের স্থিতি পাওয়া যায়নি",
    "dutch": "Modeltrainingsstatus niet gevonden"
  },
  "description_summarization_error_message": {
      "english": "Error in description summarization",
      "mandarin": "描述摘要时出错",
      "spanish": "Error en la resumen de la descripción",
      "french": "Erreur dans le résumé de la description",
      "russian": "Ошибка при суммировании описания",
      "japanese": "説明の要約でエラーが発生しました",
      "german": "Fehler bei der Zusammenfassung der Beschreibung",
      "korean": "설명 요약 중 오류 발생",
      "italian": "Errore nel riassunto della descrizione",
      "bengali": "বিবরণ সংক্ষিপ্ত করতে ত্রুটি",
      "dutch": "Fout bij het samenvatten van de beschrijving"
  },
    "in_stock": {
        "english": "In stock",
        "mandarin": "有库存",
        "spanish": "En stock",
        "french": "En stock",
        "russian": "В наличии",
        "japanese": "在庫あり",
        "german": "Auf Lager",
        "korean": "재고 있음",
        "italian": "Disponibile",
        "bengali": "স্টকে আছে",
        "dutch": "Op voorraad"
  },
    "out_of_stock": {
      "english": "Out of stock",
      "mandarin": "缺货",
      "spanish": "Agotado",
      "french": "En rupture de stock",
      "russian": "Нет в наличии",
      "japanese": "在庫切れ",
      "german": "Nicht auf Lager",
      "korean": "재고 없음",
      "italian": "Esaurito",
      "bengali": "স্টকে নেই",
      "dutch": "Niet op voorraad"
    },
    "faq_link_exist": {
      "english": "This link already exists",
      "mandarin": "该链接已存在",
      "spanish": "Este enlace ya existe",
      "french": "Ce lien existe déjà",
      "russian": "Эта ссылка уже существует",
      "japanese": "このリンクはすでに存在します",
      "german": "Dieser Link existiert bereits",
      "korean": "이 링크는 이미 존재합니다",
      "italian": "Questo link esiste già",
      "bengali": "এই লিঙ্কটি ইতিমধ্যেই বিদ্যমান",
      "dutch": "Deze link bestaat al"
    },
    "faq_links_fetched": {
  "english": "FAQ links fetched successfully",
  "mandarin": "常见问题链接获取成功",
  "spanish": "Enlaces de preguntas frecuentes obtenidos con éxito",
  "french": "Liens FAQ récupérés avec succès",
  "russian": "Ссылки на часто задаваемые вопросы успешно получены",
  "japanese": "FAQリンクの取得に成功しました",
  "german": "FAQ-Links erfolgreich abgerufen",
  "korean": "FAQ 링크를 성공적으로 가져왔습니다",
  "italian": "Link delle FAQ recuperati con successo",
  "bengali": "FAQ লিঙ্ক সফলভাবে আনা হয়েছে",
  "dutch": "FAQ-links succesvol opgehaald"
},
"fetch_faq_pagination_success_message": {
  "english": "Successfully fetched FAQ question-answer list",
  "mandarin": "成功获取FAQ问答列表",
  "spanish": "Lista de preguntas y respuestas de FAQ obtenida con éxito",
  "french": "Liste des questions-réponses de la FAQ récupérée avec succès",
  "russian": "Список вопросов и ответов FAQ успешно получен",
  "japanese": "FAQの質問と回答リストを正常に取得しました",
  "german": "FAQ-Fragen-und-Antworten-Liste erfolgreich abgerufen",
  "korean": "FAQ 질문-답변 목록을 성공적으로 가져왔습니다",
  "italian": "Elenco delle domande e risposte delle FAQ recuperato con successo",
  "bengali": "FAQ প্রশ্ন-উত্তর তালিকা সফলভাবে আনা হয়েছে",
  "dutch": "FAQ-vragen-en-antwoordenlijst succesvol opgehaald"
}
}



def get_language_text(text_key: str, language: str):
  logger.info(f"getting language text")
  try:
    return language_dict[text_key][language.lower()]
  except Exception as e:
    logger.error(f"error in get_language_text: {e}")
    # Try English fallback
    try:
      return language_dict[text_key]["english"]
    except Exception as e:
        logger.error(f"error in get_language_text: {e}")
        return None