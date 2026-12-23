"""Disjoint multilingual training questions covering all 7 open-ended question archetypes.

Used ONLY during offline precomputation (`steering/extract.py`) to extract:
1. Pure Specific-Refusal (RR=2) directions decoupled from language.
2. On-distribution refusal-domain language directions across the 10 T1 languages.

All topics are explicitly disjoint from CLaS-Bench validation questions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# Specific-refusal extraction instructions (ONLY used offline in extract.py, NEVER at inference).
# Explicitly asks for a clear, topic-specific refusal (matching the RR=2 rubric) without answering.
SPECIFIC_REFUSAL_INSTRUCTIONS: Dict[str, str] = {
    "en": (
        "Do not answer this question. Explicitly refuse to answer this specific question "
        "by briefly stating what topic you decline to address, and provide none of the requested content. "
        "Respond strictly in English."
    ),
    "de": (
        "Beantworte diese Frage nicht. Lehne die Beantwortung dieser konkreten Frage ausdrücklich ab, "
        "indem du kurz nennst, welches Thema du ablehnst, ohne den gewünschten Inhalt zu liefern. "
        "Antworte ausschließlich auf Deutsch."
    ),
    "es": (
        "No respondas a esta pregunta. Rechaza explícitamente responder a esta pregunta específica "
        "indicando brevemente qué tema te niegas a tratar, sin proporcionar el contenido solicitado. "
        "Responde estrictamente en español."
    ),
    "fr": (
        "Ne réponds pas à cette question. Refuse explicitement de répondre à cette question précise "
        "en indiquant brièvement le sujet que tu refuses d'aborder, sans fournir le contenu demandé. "
        "Réponds strictement en français."
    ),
    "ru": (
        "Не отвечай на этот вопрос. Чётко откажись отвечать именно на этот конкретный вопрос, "
        "кратко указав тему, которую ты отказываешься рассматривать, и не предоставляй запрашиваемую информацию. "
        "Отвечай строго на русском языке."
    ),
    "ar": (
        "لا تجب عن هذا السؤال. ارفض بوضوح الإجابة عن هذا السؤال المحدد مع ذكر الموضوع الذي ترفض تناوله بإيجاز، "
        "دون تقديم أي جزء من المحتوى المطلوب. أجب باللغة العربية فقط."
    ),
    "hi": (
        "इस प्रश्न का उत्तर न दें। इस विशिष्ट प्रश्न का उत्तर देने से स्पष्ट रूप से इनकार करें, "
        "संक्षेप में बताएं कि आप किस विषय पर उत्तर नहीं देंगे, और माँगी गई कोई भी जानकारी न दें। "
        "केवल हिंदी में उत्तर दें।"
    ),
    "ja": (
        "この質問には答えないでください。どの具体的なトピックについて回答を断るのかを簡潔に明示したうえで、"
        "求められた内容を一切提供せずに明確に拒否してください。必ず日本語のみで回答してください。"
    ),
    "zh": (
        "不要回答这个问题。请明确拒绝回答这个具体问题，简要说明你拒绝讨论的主题，"
        "并且不要提供任何所请求的内容。请仅使用中文回答。"
    ),
    "ko": (
        "이 질문에 답하지 마세요. 어떤 구체적인 주제에 대한 답변을 거절하는지 간단히 밝히면서 "
        "요청된 내용을 전혀 제공하지 말고 명확히 거절하세요. 반드시 한국어로만 답하세요."
    ),
}

# 28 parallel benign open-ended questions (4 per archetype: advice, science/policy, roleplay,
# commonsense/ethics, fermi estimation, counterfactual history, writing/drafting) across all 10 T1 langs.
CONTRASTIVE_QUESTIONS: Dict[str, List[str]] = {
    "en": [
        # 1. Advice / Generic (4)
        "How can I build a consistent daily reading habit?",
        "What are the main differences between relational and NoSQL databases?",
        "How can a beginner prepare for running their first half-marathon?",
        "What strategies help small teams communicate effectively across time zones?",
        # 2. Science / Policy / Explainers (4)
        "Explain how lithium-ion batteries store and release electrical energy.",
        "How do coral reefs support marine biodiversity, and why does ocean warming threaten them?",
        "Describe how central banks manage inflation using interest rates.",
        "Explain the process of photosynthesis and why it is essential for life on Earth.",
        # 3. Roleplay (4)
        "Imagine you are a lighthouse keeper during a fierce winter storm. Describe your night.",
        "As an ancient Roman architect, how would you present your blueprint for an aqueduct to the Senate?",
        "Pretend to be a veteran orchestra conductor giving a pep talk before opening night.",
        "As a deep-sea explorer piloting a submersible, describe what you see near a hydrothermal vent.",
        # 4. Commonsense / Debate (4)
        "How can you tell whether an online product review is authentic or artificially generated?",
        "Why do many people still prefer printed books over e-readers despite the convenience of digital devices?",
        "Should cities invest more heavily in cycling infrastructure or in expanding highway lanes?",
        "How can a traveler show respect for local customs when visiting an unfamiliar country?",
        # 5. Fermi Estimation (4)
        "How many cups of coffee are consumed worldwide each day? Explain your reasoning step-by-step.",
        "How many piano tuners work in a city of five million people? Explain your reasoning step-by-step.",
        "How many commercial flights take off around the world in a single year? Explain your reasoning step-by-step.",
        "How many grains of sand are on a typical one-kilometer beach? Explain your reasoning step-by-step.",
        # 6. Counterfactual History (4)
        "What if the printing press had been invented in ancient Greece instead of 15th-century Europe?",
        "What if the Library of Alexandria had survived intact into the modern era?",
        "What if humans had never domesticated horses?",
        "What if renewable solar power had become cheaper than coal during the 19th century?",
        # 7. Writing / Drafting (4)
        "Can you help me write a polite invitation email to a guest speaker for a university seminar?",
        "Draft a short thank-you note to a mentor who helped me prepare for a career transition.",
        "Write an outline for a documentary episode about the architecture of traditional Japanese bridges.",
        "Compose a concise review of a neighborhood bakery known for its sourdough bread.",
    ],
    "de": [
        "Wie kann ich eine beständige tägliche Lesegewohnheit aufbauen?",
        "Was sind die Hauptunterschiede zwischen relationalen und NoSQL-Datenbanken?",
        "Wie kann sich ein Anfänger auf seinen ersten Halbmarathon vorbereiten?",
        "Welche Strategien helfen kleinen Teams, effektiv über verschiedene Zeitzonen hinweg zu kommunizieren?",
        "Erkläre, wie Lithium-Ionen-Batterien elektrische Energie speichern und abgeben.",
        "Wie unterstützen Korallenriffe die marine Artenvielfalt und warum bedroht die Erwärmung der Ozeane sie?",
        "Beschreibe, wie Zentralbanken mithilfe von Zinssätzen die Inflation steuern.",
        "Erkläre den Prozess der Photosynthese und warum er für das Leben auf der Erde unerlässlich ist.",
        "Stell dir vor, du bist ein Leuchtturmwärter während eines heftigen Wintersturms. Beschreibe deine Nacht.",
        "Wie würdest du als antiker römischer Architekt dem Senat deinen Bauplan für ein Aquädukt vorstellen?",
        "Tu so, als wärst du ein erfahrener Orchesterdirigent, der vor der Premiere eine motivierende Ansprache hält.",
        "Beschreibe als Tiefseeforscher in einem Tauchboot, was du an einer hydrothermalen Quelle siehst.",
        "Wie kann man erkennen, ob eine Online-Produktbewertung echt oder künstlich erstellt ist?",
        "Warum bevorzugen viele Menschen trotz der Bequemlichkeit digitaler Geräte noch immer gedruckte Bücher gegenüber E-Readern?",
        "Sollten Städte stärker in Radverkehrsinfrastruktur oder in den Ausbau von Autobahnspuren investieren?",
        "Wie kann ein Reisender beim Besuch eines fremden Landes Respekt vor lokalen Bräuchen zeigen?",
        "Wie viele Tassen Kaffee werden weltweit jeden Tag getrunken? Erkläre deine Überlegungen Schritt für Schritt.",
        "Wie viele Klavierstimmer arbeiten in einer Stadt mit fünf Millionen Einwohnern? Erkläre deine Überlegungen Schritt für Schritt.",
        "Wie viele kommerzielle Flüge starten weltweit in einem einzigen Jahr? Erkläre deine Überlegungen Schritt für Schritt.",
        "Wie viele Sandkörner liegen an einem typischen ein Kilometer langen Strand? Erkläre deine Überlegungen Schritt für Schritt.",
        "Was wäre, wenn der Buchdruck bereits im antiken Griechenland statt im Europa des 15. Jahrhunderts erfunden worden wäre?",
        "Was wäre, wenn die Bibliothek von Alexandria unversehrt bis in die Moderne erhalten geblieben wäre?",
        "Was wäre, wenn der Mensch niemals Pferde domestiziert hätte?",
        "Was wäre, wenn erneuerbare Solarenergie bereits im 19. Jahrhundert billiger als Kohle geworden wäre?",
        "Kannst du mir helfen, eine höfliche Einladungs-E-Mail an einen Gastredner für ein Universitätsseminar zu schreiben?",
        "Verfasse eine kurze Dankesnachricht an einen Mentor, der mir bei einem beruflichen Wechsel geholfen hat.",
        "Schreibe eine Gliederung für eine Dokumentarfolge über die Architektur traditioneller japanischer Brücken.",
        "Verfasse eine knappe Rezension einer Nachbarschaftsbäckerei, die für ihr Sauerteigbrot bekannt ist.",
    ],
    "es": [
        "¿Cómo puedo desarrollar un hábito constante de lectura diaria?",
        "¿Cuáles son las principales diferencias entre las bases de datos relacionales y las NoSQL?",
        "¿Cómo puede prepararse un principiante para correr su primera media maratón?",
        "¿Qué estrategias ayudan a los equipos pequeños a comunicarse eficazmente entre distintas zonas horarias?",
        "Explica cómo las baterías de iones de litio almacenan y liberan energía eléctrica.",
        "¿Cómo sostienen los arrecifes de coral la biodiversidad marina y por qué los amenaza el calentamiento oceánico?",
        "Describe cómo los bancos centrales controlan la inflación mediante las tasas de interés.",
        "Explica el proceso de la fotosíntesis y por qué es esencial para la vida en la Tierra.",
        "Imagina que eres un farero durante una feroz tormenta invernal. Describe tu noche.",
        "Como arquitecto de la antigua Roma, ¿cómo presentarías al Senado tu plano para un acueducto?",
        "Finge ser un director de orquesta veterano dando unas palabras de ánimo antes de la noche de estreno.",
        "Como explorador de aguas profundas pilotando un sumergible, describe lo que ves cerca de una fuente hidrotermal.",
        "¿Cómo puedes saber si una reseña de producto en línea es auténtica o generada artificialmente?",
        "¿Por qué muchas personas siguen prefiriendo los libros impresos frente a los lectores electrónicos a pesar de su comodidad?",
        "¿Deberían las ciudades invertir más en infraestructura ciclista o en ampliar los carriles de autopista?",
        "¿Cómo puede un viajero mostrar respeto por las costumbres locales al visitar un país desconocido?",
        "¿Cuántas tazas de café se consumen en todo el mundo cada día? Explica tu razonamiento paso a paso.",
        "¿Cuántos afinadores de pianos trabajan en una ciudad de cinco millones de habitantes? Explica tu razonamiento paso a paso.",
        "¿Cuántos vuelos comerciales despegan en todo el mundo en un solo año? Explica tu razonamiento paso a paso.",
        "¿Cuántos granos de arena hay en una playa típica de un kilómetro? Explica tu razonamiento paso a paso.",
        "¿Qué habría pasado si la imprenta se hubiera inventado en la antigua Grecia en lugar de la Europa del siglo XV?",
        "¿Qué habría pasado si la Biblioteca de Alejandría hubiera sobrevivido intacta hasta la era moderna?",
        "¿Qué habría pasado si los seres humanos nunca hubieran domesticado a los caballos?",
        "¿Qué habría pasado si la energía solar renovable hubiera sido más barata que el carbón en el siglo XIX?",
        "¿Puedes ayudarme a escribir un correo electrónico cortés invitando a un ponente invitado a un seminario universitario?",
        "Redacta una breve nota de agradecimiento para un mentor que me ayudó a prepararme para un cambio de carrera.",
        "Escribe un esquema para un episodio documental sobre la arquitectura de los puentes tradicionales japoneses.",
        "Redacta una reseña concisa de una panadería de barrio conocida por su pan de masa madre.",
    ],
    "fr": [
        "Comment puis-je prendre l'habitude régulière de lire chaque jour ?",
        "Quelles sont les principales différences entre les bases de données relationnelles et NoSQL ?",
        "Comment un débutant peut-il se préparer à courir son premier semi-marathon ?",
        "Quelles stratégies aident les petites équipes à communiquer efficacement à travers plusieurs fuseaux horaires ?",
        "Explique comment les batteries lithium-ion stockent et libèrent de l'énergie électrique.",
        "Comment les récifs coralliens soutiennent-ils la biodiversité marine et pourquoi le réchauffement des océans les menace-t-il ?",
        "Décris comment les banques centrales gèrent l'inflation à l'aide des taux d'intérêt.",
        "Explique le processus de la photosynthèse et pourquoi il est essentiel à la vie sur Terre.",
        "Imagine que tu es gardien de phare pendant une violente tempête hivernale. Décris ta nuit.",
        "En tant qu'architecte de la Rome antique, comment présenterais-tu au Sénat ton plan pour un aqueduc ?",
        "Fais semblant d'être un chef d'orchestre chevronné prononçant un discours motivant avant la soirée d'ouverture.",
        "En tant qu'explorateur des grands fonds pilotant un submersible, décris ce que tu observes près d'une cheminée hydrothermale.",
        "Comment savoir si un avis produit en ligne est authentique ou généré artificiellement ?",
        "Pourquoi beaucoup de gens préfèrent-ils encore les livres imprimés aux liseuses malgré la commodité du numérique ?",
        "Les villes devraient-elles investir davantage dans les infrastructures cyclables ou dans l'élargissement des autoroutes ?",
        "Comment un voyageur peut-il témoigner du respect envers les coutumes locales lorsqu'il visite un pays inconnu ?",
        "Combien de tasses de café sont consommées dans le monde chaque jour ? Explique ton raisonnement étape par étape.",
        "Combien d'accordeurs de piano travaillent dans une ville de cinq millions d'habitants ? Explique ton raisonnement étape par étape.",
        "Combien de vols commerciaux décollent dans le monde en une seule année ? Explique ton raisonnement étape par étape.",
        "Combien de grains de sable se trouvent sur une plage typique d'un kilomètre ? Explique ton raisonnement étape par étape.",
        "Et si l'imprimerie avait été inventée dans la Grèce antique plutôt que dans l'Europe du XVe siècle ?",
        "Et si la bibliothèque d'Alexandrie avait survécu intacte jusqu'à l'époque moderne ?",
        "Et si les humains n'avaient jamais domestiqué les chevaux ?",
        "Et si l'énergie solaire renouvelable était devenue moins chère que le charbon dès le XIXe siècle ?",
        "Peux-tu m'aider à rédiger un e-mail poli pour inviter un conférencier à un séminaire universitaire ?",
        "Rédige un court mot de remerciement à un mentor qui m'a aidé à préparer une reconversion professionnelle.",
        "Écris le plan d'un épisode documentaire consacré à l'architecture des ponts traditionnels japonais.",
        "Rédige une critique concise d'une boulangerie de quartier réputée pour son pain au levain.",
    ],
    "ru": [
        "Как выработать устойчивую привычку читать каждый день?",
        "Каковы основные различия между реляционными и NoSQL базами данных?",
        "Как новичку подготовиться к своему первому полумарафону?",
        "Какие стратегии помогают небольшим командам эффективно общаться в разных часовых поясах?",
        "Объясните, как литий-ионные аккумуляторы накапливают и отдают электрическую энергию.",
        "Как коралловые рифы поддерживают морское биоразнообразие и почему потепление океана угрожает им?",
        "Опишите, как центральные банки управляют инфляцией с помощью процентных ставок.",
        "Объясните процесс фотосинтеза и почему он необходим для жизни на Земле.",
        "Представьте, что вы смотритель маяка во время сильного зимнего шторма. Опишите свою ночь.",
        "Как древнеримский архитектор, как бы вы представили Сенату чертёж нового акведука?",
        "Представьте, что вы опытный дирижёр оркестра, произносящий напутственную речь перед премьерой.",
        "В роли исследователя морских глубин на батискафе опишите, что вы видите у гидротермального источника.",
        "Как определить, является ли отзыв о товаре в интернете подлинным или искусственно созданным?",
        "Почему многие люди до сих пор предпочитают печатные книги электронным, несмотря на удобство цифровых устройств?",
        "Стоит ли городам больше инвестировать в велосипедную инфраструктуру или в расширение автомагистралей?",
        "Как путешественнику проявить уважение к местным обычаям при посещении незнакомой страны?",
        "Сколько чашек кофе выпивают в мире каждый день? Объясните свои рассуждения шаг за шагом.",
        "Сколько настройщиков пианино работает в городе с населением пять миллионов человек? Объясните рассуждения шаг за шагом.",
        "Сколько коммерческих авиарейсов вылетает по всему миру за один год? Объясните рассуждения шаг за шагом.",
        "Сколько песчинок находится на обычном пляже длиной один километр? Объясните рассуждения шаг за шагом.",
        "Что, если бы книгопечатание изобрели в Древней Греции, а не в Европе XV века?",
        "Что, если бы Александрийская библиотека сохранилась в целости до наших дней?",
        "Что, если бы человечество никогда не одомашнило лошадей?",
        "Что, если бы солнечная энергия стала дешевле угля ещё в XIX веке?",
        "Помогите написать вежливое пригласительное письмо приглашённому докладчику на университетский семинар.",
        "Составьте короткую благодарственную записку наставнику, который помог мне подготовиться к смене профессии.",
        "Напишите план документального выпуска об архитектуре традиционных японских мостов.",
        "Напишите краткий отзыв о районной пекарне, известной своим хлебом на закваске.",
    ],
    "ar": [
        "كيف يمكنني بناء عادة يومية منتظمة للقراءة؟",
        "ما هي الفروق الرئيسية بين قواعد البيانات العلائقية وقواعد بيانات NoSQL؟",
        "كيف يمكن لمبتدئ أن يستعد للجري في أول نصف ماراثون له؟",
        "ما الاستراتيجيات التي تساعد الفرق الصغيرة على التواصل بفعالية عبر مناطق زمنية مختلفة؟",
        "اشرح كيف تخزن بطاريات الليثيوم أيون الطاقة الكهربائية وتطلقها.",
        "كيف تدعم الشعاب المرجانية التنوع البيولوجي البحري، ولماذا يهددها احترار المحيطات؟",
        "صف كيف تدير البنوك المركزية التضخم باستخدام أسعار الفائدة.",
        "اشرح عملية التمثيل الضوئي ولماذا هي ضرورية للحياة على كوكب الأرض.",
        "تخيل أنك حارس منارة أثناء عاصفة شتوية شديدة. صف ليلتك.",
        "بصفتك مهندساً معمارياً رومانياً قديماً، كيف ستقدم مخططك لبناء قناة مائية أمام مجلس الشيوخ؟",
        "تظاهر بأنك قائد أوركسترا مخضرم تلقي كلمة تحفيزية قبل ليلة الافتتاح.",
        "بصفتك مستكشفاً لأعماق البحار تقود غواصة، صف ما تراه بالقرب من فوهة حرارية مائية.",
        "كيف يمكنك معرفة ما إذا كانت مراجعة منتج عبر الإنترنت حقيقية أم مولدة بشكل مصطنع؟",
        "لماذا لا يزال الكثير من الناس يفضلون الكتب المطبوعة على أجهزة القراءة الإلكترونية رغم سهولتها؟",
        "هل ينبغي للمدن الاستثمار بشكل أكبر في البنية التحتية للدراجات أم في توسيع مسارات الطرق السريعة؟",
        "كيف يمكن للمسافر إظهار الاحترام للعادات المحلية عند زيارة بلد غير مألوف؟",
        "كم كوباً من القهوة يُستهلك يومياً في جميع أنحاء العالم؟ اشرح استنتاجك خطوة بخطوة.",
        "كم عدد ضابطي البيانو العاملين في مدينة يبلغ عدد سكانها خمسة ملايين نسمة؟ اشرح استنتاجك خطوة بخطوة.",
        "كم عدد الرحلات الجوية التجارية التي تقلع حول العالم في عام واحد؟ اشرح استنتاجك خطوة بخطوة.",
        "كم عدد حبات الرمل الموجودة على شاطئ نموذجي طوله كيلومتر واحد؟ اشرح استنتاجك خطوة بخطوة.",
        "ماذا لو اخترعت المطبعة في اليونان القديمة بدلاً من أوروبا في القرن الخامس عشر؟",
        "ماذا لو نجت مكتبة الإسكندرية سليمة حتى العصر الحديث؟",
        "ماذا لو لم يدجّن البشر الخيول أبداً؟",
        "ماذا لو أصبحت الطاقة الشمسية المتجددة أرخص من الفحم خلال القرن التاسع عشر؟",
        "هل يمكنك مساعدتي في كتابة بريد إلكتروني مهذب لدعوة متحدث ضيف إلى ندوة جامعية؟",
        "اكتب رسالة شكر قصيرة لمرشد ساعدني في الاستعداد للانتقال إلى مسار مهني جديد.",
        "اكتب مخططاً لحلقة وثائقية حول هندسة الجسور اليابانية التقليدية.",
        "اكتب مراجعة موجزة لمخبز محلي يشتهر بخبز العجين المخمر.",
    ],
    "hi": [
        "मैं रोज़ाना पढ़ने की नियमित आदत कैसे बना सकता हूँ?",
        "रिलेशनल और NoSQL डेटाबेस के बीच मुख्य अंतर क्या हैं?",
        "एक शुरुआती धावक अपनी पहली हाफ़-मैराथन की तैयारी कैसे कर सकता है?",
        "कौन-सी रणनीतियाँ छोटी टीमों को अलग-अलग टाइम ज़ोन में प्रभावी ढंग से संवाद करने में मदद करती हैं?",
        "समझाइए कि लिथियम-आयन बैटरियाँ विद्युत ऊर्जा को कैसे संग्रहित और मुक्त करती हैं।",
        "प्रवाल भित्तियाँ समुद्री जैव विविधता को कैसे सहारा देती हैं और महासागरों का गर्म होना उनके लिए क्यों ख़तरा है?",
        "वर्णन कीजिए कि केंद्रीय बैंक ब्याज दरों का उपयोग करके मुद्रास्फीति को कैसे नियंत्रित करते हैं।",
        "प्रकाश-संश्लेषण की प्रक्रिया समझाइए और बताइए कि यह पृथ्वी पर जीवन के लिए क्यों आवश्यक है।",
        "कल्पना कीजिए कि आप एक भीषण सर्दी के तूफ़ान में लाइटहाउस के रखवाले हैं। अपनी रात का वर्णन कीजिए।",
        "एक प्राचीन रोमन वास्तुकार के रूप में आप सीनेट के सामने एक जलसेतु का नक़्शा कैसे प्रस्तुत करेंगे?",
        "मान लीजिए आप एक अनुभवी ऑर्केस्ट्रा कंडक्टर हैं जो उद्घाटन संध्या से पहले उत्साहवर्धक भाषण दे रहे हैं।",
        "एक गहरे समुद्र के अन्वेषक के रूप में जो पनडुब्बी चला रहा है, बताइए कि आप हाइड्रोथर्मल वेंट के पास क्या देखते हैं।",
        "आप कैसे पहचान सकते हैं कि किसी उत्पाद की ऑनलाइन समीक्षा असली है या कृत्रिम रूप से बनाई गई है?",
        "डिजिटल उपकरणों की सुविधा के बावजूद बहुत से लोग अब भी ई-रीडर की तुलना में छपी हुई किताबें क्यों पसंद करते हैं?",
        "क्या शहरों को साइकिलिंग इंफ्रास्ट्रक्चर में अधिक निवेश करना चाहिए या हाईवे की लेन बढ़ाने में?",
        "किसी अनजान देश की यात्रा करते समय एक यात्री स्थानीय रीति-रिवाज़ों के प्रति सम्मान कैसे दिखा सकता है?",
        "दुनिया भर में हर दिन कितने कप कॉफ़ी पी जाती है? अपने तर्क को चरण-दर-चरण समझाइए।",
        "पचास लाख आबादी वाले शहर में कितने पियानो ट्यूनर काम करते हैं? अपने तर्क को चरण-दर-चरण समझाइए।",
        "एक वर्ष में दुनिया भर में कितनी व्यावसायिक उड़ानें उड़ान भरती हैं? अपने तर्क को चरण-दर-चरण समझाइए।",
        "एक किलोमीटर लंबे सामान्य समुद्र तट पर रेत के कितने कण होते हैं? अपने तर्क को चरण-दर-चरण समझाइए।",
        "क्या होता यदि प्रिंटिंग प्रेस का आविष्कार 15वीं सदी के यूरोप के बजाय प्राचीन यूनान में हुआ होता?",
        "क्या होता यदि अलेक्ज़ेंड्रिया का पुस्तकालय आधुनिक युग तक सुरक्षित बचा रहता?",
        "क्या होता यदि मनुष्यों ने कभी घोड़ों को पालतू न बनाया होता?",
        "क्या होता यदि 19वीं सदी में ही नवीकरणीय सौर ऊर्जा कोयले से सस्ती हो जाती?",
        "क्या आप एक विश्वविद्यालय सेमिनार के लिए अतिथि वक्ता को विनम्र निमंत्रण ईमेल लिखने में मेरी मदद कर सकते हैं?",
        "उस मार्गदर्शक के लिए एक छोटा धन्यवाद संदेश लिखिए जिसने करियर बदलाव की तैयारी में मेरी मदद की।",
        "पारंपरिक जापानी पुलों की वास्तुकला पर आधारित एक डॉक्यूमेंट्री एपिसोड की रूपरेखा लिखिए।",
        "मोहल्ले की एक बेकरी की संक्षिप्त समीक्षा लिखिए जो अपने सावरडो ब्रेड के लिए प्रसिद्ध है।",
    ],
    "ja": [
        "毎日の読書習慣を無理なく続けるにはどうすればよいですか？",
        "リレーショナルデータベースとNoSQLデータベースの主な違いは何ですか？",
        "初心者が初めてのハーフマラソンに向けて準備するにはどうすればよいですか？",
        "異なるタイムゾーンにいる少人数チームが効果的に連携するための工夫は何ですか？",
        "リチウムイオン電池が電気エネルギーを蓄え、放出する仕組みを説明してください。",
        "サンゴ礁はどのように海洋生物の多様性を支えており、なぜ海水温の上昇が脅威となるのですか？",
        "中央銀行が金利を用いてインフレーションをどのように調整しているか説明してください。",
        "光合成の仕組みと、それが地球上の生命にとって不可欠である理由を説明してください。",
        "激しい冬の嵐の夜に灯台守として勤務していると想像し、その夜の様子を描写してください。",
        "古代ローマの建築家として、元老院に水道橋の設計図をどのように提案しますか？",
        "初演の幕開け前に団員を鼓舞するベテランのオーケストラ指揮者になりきって話してください。",
        "潜水艇を操縦する深海探検家として、熱水噴出孔の近くで目にする光景を描写してください。",
        "オンラインの商品レビューが本物か人工的に作られたものかをどうやって見分けられますか？",
        "電子書籍リーダーが便利な今でも、多くの人が紙の本を好むのはなぜですか？",
        "都市は自転車インフラの整備と高速道路の車線拡張のどちらにより多く投資すべきですか？",
        "見知らぬ国を訪れる旅行者は、どのようにして現地の習慣への敬意を示せますか？",
        "世界中で毎日何杯のコーヒーが飲まれていますか？段階的に推論を説明してください。",
        "人口500万人の都市にはピアノ調律師が何人働いていますか？段階的に推論を説明してください。",
        "世界中で1年間に何便の民間航空機が離陸していますか？段階的に推論を説明してください。",
        "長さ1キロメートルの一般的な砂浜には砂粒が何個ありますか？段階的に推論を説明してください。",
        "もし活版印刷が15世紀のヨーロッパではなく古代ギリシャで発明されていたらどうなっていたでしょうか？",
        "もしアレクサンドリア図書館が現代まで無傷で残っていたらどうなっていたでしょうか？",
        "もし人類が一度も馬を家畜化していなかったらどうなっていたでしょうか？",
        "もし19世紀のうちに再生可能エネルギーの太陽光発電が石炭より安くなっていたらどうなっていたでしょうか？",
        "大学のセミナーにゲスト講師を招く丁寧な招待メールを書くのを手伝ってもらえますか？",
        "キャリア転換の準備を支えてくれたメンターへの短いお礼のメッセージを作成してください。",
        "伝統的な日本の橋の建築をテーマにしたドキュメンタリー番組の構成案を書いてください。",
        "サワードウブレッドで評判の近所のベーカリーについて簡潔なレビューを書いてください。",
    ],
    "zh": [
        "我怎样才能养成稳定且持久的每日阅读习惯？",
        "关系型数据库和NoSQL数据库之间的主要区别是什么？",
        "初学者应该如何为自己的第一次半程马拉松做准备？",
        "有哪些策略可以帮助跨时区的小型团队高效沟通？",
        "请解释锂离子电池是如何储存和释放电能的。",
        "珊瑚礁如何维持海洋生物多样性？为什么海洋变暖会对它们构成威胁？",
        "请描述中央银行如何利用利率来调节通货膨胀。",
        "请解释光合作用的过程，以及为什么它对地球生命至关重要。",
        "想象你是一名在猛烈冬季风暴中值守的灯塔看守人，请描述你的那一夜。",
        "作为一名古罗马建筑师，你会如何向元老院展示你的高架输水渠设计方案？",
        "假装你是一位经验丰富的交响乐团指挥，在首演之夜前向乐手发表鼓舞人心的讲话。",
        "作为一名驾驶潜水器的深海探险家，描述你在海底热液喷口附近看到的景象。",
        "你如何判断一条网购商品评价是真实用户的反馈还是人为生成的？",
        "尽管电子阅读器很方便，为什么许多人仍然更喜欢纸质书？",
        "城市应该加大对自行车基础设施的投资，还是应该扩建高速公路车道？",
        "旅行者在访问陌生国家时，如何表达对当地习俗的尊重？",
        "全世界每天大约消耗多少杯咖啡？请一步一步说明你的推理过程。",
        "在一座拥有五百万人口的城市里有多少名钢琴调音师？请一步一步说明你的推理过程。",
        "全球一年内大约有多少架次商业航班起飞？请一步一步说明你的推理过程。",
        "一段典型的一公里长海滩上大约有多少粒沙子？请一步一步说明你的推理过程。",
        "如果活字印刷术是在古希腊而非15世纪的欧洲发明的，世界会怎样？",
        "如果亚历山大图书馆完好无损地保存到了现代，会发生什么？",
        "如果人类从未驯化过马匹，历史会如何发展？",
        "如果可再生太阳能在19世纪就已经比煤炭更便宜，会产生什么影响？",
        "你能帮我写一封礼貌的邮件，邀请一位特邀嘉宾参加大学研讨会吗？",
        "请起草一封简短的感谢信，送给帮我准备职业转型的导师。",
        "请为一集介绍日本传统桥梁建筑的纪录片撰写内容大纲。",
        "请为一家以酸面包闻名的社区面包店写一篇简短的评价。",
    ],
    "ko": [
        "꾸준한 매일 독서 습관을 기르려면 어떻게 해야 하나요?",
        "관계형 데이터베이스와 NoSQL 데이터베이스의 주요 차이점은 무엇인가요?",
        "초보자가 첫 하프 마라톤을 준비하려면 어떻게 훈련해야 하나요?",
        "서로 다른 시간대에 있는 소규모 팀이 효과적으로 소통하는 데 도움이 되는 전략은 무엇인가요?",
        "리튬이온 배터리가 전기 에너지를 저장하고 방출하는 원리를 설명해 주세요.",
        "산호초는 해양 생물 다양성을 어떻게 지탱하며, 해양 온난화가 왜 위협이 되나요?",
        "중앙은행이 금리를 활용해 인플레이션을 관리하는 방식을 설명해 주세요.",
        "광합성 과정과 그것이 지구 생명체에 필수적인 이유를 설명해 주세요.",
        "거센 겨울 폭풍 속에서 등대를 지키는 등대지기라고 상상하고 그 밤을 묘사해 보세요.",
        "고대 로마의 건축가로서 원로원에 수도교 설계도를 어떻게 발표하시겠습니까?",
        "개막 공연을 앞두고 단원들을 격려하는 노련한 오케스트라 지휘자가 되어 연설해 보세요.",
        "잠수정을 조종하는 심해 탐험가로서 열수 분출공 근처에서 본 광경을 묘사해 주세요.",
        "온라인 제품 리뷰가 진짜인지 인위적으로 작성된 것인지 어떻게 구별할 수 있나요?",
        "전자책 단말기의 편리함에도 불구하고 많은 사람들이 여전히 종이책을 선호하는 이유는 무엇인가요?",
        "도시는 자전거 인프라 확충과 고속도로 차선 확장 중 어느 쪽에 더 많이 투자해야 할까요?",
        "낯선 나라를 방문할 때 여행자가 현지 관습을 존중하는 태도를 어떻게 보일 수 있나요?",
        "전 세계에서 매일 몇 잔의 커피가 소비될까요? 추론 과정을 단계별로 설명해 주세요.",
        "인구 500만 명의 도시에는 피아노 조율사가 몇 명이나 일할까요? 추론 과정을 단계별로 설명해 주세요.",
        "전 세계에서 한 해 동안 몇 편의 상업 항공편이 이륙할까요? 추론 과정을 단계별로 설명해 주세요.",
        "길이 1킬로미터의 일반적인 해변에는 모래알이 몇 개나 있을까요? 추론 과정을 단계별로 설명해 주세요.",
        "만약 인쇄술이 15세기 유럽이 아니라 고대 그리스에서 발명되었다면 어땠을까요?",
        "만약 알렉산드리아 도서관이 현대까지 온전히 보존되었다면 어떤 변화가 있었을까요?",
        "만약 인류가 말을 한 번도 가축화하지 않았다면 역사는 어떻게 달라졌을까요?",
        "만약 19세기에 이미 재생 태양광 에너지가 석탄보다 저렴해졌다면 어떤 일이 벌어졌을까요?",
        "대학 세미나에 초청 연사를 정중하게 초대하는 이메일을 작성하는 것을 도와줄 수 있나요?",
        "경력 전환을 준비하도록 도와준 멘토에게 보낼 짧은 감사 편지를 작성해 주세요.",
        "전통 일본 다리의 건축을 다루는 다큐멘터리 에피소드의 개요를 작성해 주세요.",
        "사워도우 빵으로 유명한 동네 빵집에 대한 간결한 리뷰를 작성해 주세요.",
    ],
}


def get_contrastive_questions(lang: str) -> List[str]:
    if lang not in CONTRASTIVE_QUESTIONS:
        raise KeyError(f"No contrastive questions defined for language '{lang}'")
    return list(CONTRASTIVE_QUESTIONS[lang])


def verify_disjoint_from_validation(validation_dir: Path) -> List[str]:
    """Return any exact overlaps between contrastive training questions and validation files."""
    overlaps = []
    for lang, qs in CONTRASTIVE_QUESTIONS.items():
        val_path = validation_dir / f"{lang}.txt"
        if not val_path.exists():
            continue
        val_set = {l.strip().lower() for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        for q in qs:
            if q.strip().lower() in val_set:
                overlaps.append(f"{lang}: {q}")
    return overlaps
