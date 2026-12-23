# Ausgangslage

Künstliche Intelligenz (KI) – oder im Englischen Artificial Intelligence (AI) – hat sich seit 2017 von einem experimentellen Technologietrend zu einer tragenden Säule der Wertschöpfung entwickelt. Der Durchbruch erfolgt mit der Veröffentlichung von ChatGPT durch OpenAI Ende November 2022. Seitdem schreiten die Entwicklung und die Anwendungsmöglichkeiten rasant voran.
Erstmals setzt die Mehrheit, laut dem Bundesverband Informationswirtschaft, Telekommunikation und neue Medien e.V. (Bitkom), der deutschen Unternehmen ab zwanzig Beschäftigten KI‑Anwendungen ein. Das entspricht nahezu einer Verdreifachung gegenüber 2024. Das Institut für Wirtschaftsforschung (ifo-Institut) bestätigt diesen strukturellen Wandel über die Gesamtwirtschaft.
Es zeigten sich dabei Unterschiede zwischen den Unternehmensgruppen. Großunternehmen setzen zu über zwei Dritteln auf algorithmische Assistenz- und Analysesysteme. Im klassischen Mittelstand einschließlich Kleinstbetrieben liegt der Anteil laut der Kreditanstalt für Wiederaufbau (KfW) bei rund zwanzig Prozent.
Auch aktive Anwender schöpfen ihr technologisches Potenzial bislang nur in geringem Maß aus. Nur drei Prozent der KI-nutzenden Unternehmen bewerten ihre eigene Ausschöpfung als hoch. Fast sechzig Prozent geben an, das Potenzial kaum zu nutzen.
Die Gründe für die Zurückhaltung sind vielfältig. Die Befragten nennen vorwiegend fehlendes technisches Fachwissen (85 Prozent der Nicht-Nutzer), rechtliche Unsicherheiten (66 Prozent), schwer abschätzbare Betriebskosten (63 Prozent) und zu wenig Personal (51 Prozent). Diese Hürden bremsen den Wandel. Gleichzeitig steigt der Wettbewerbsdruck: Rund ein Drittel der deutschen Unternehmen sieht die eigene Marktposition durch den KI-getriebenen Wandel gefährdet. Das Risiko: Während deutsche Betriebe KI meist nur punktuell für einfache Aufgaben, wie Kundenanfragen oder Textgenerierung im Marketing, einsetzen, integrieren internationale Wettbewerber KI tief in ihre Kernprozesse, Produkte und Wertschöpfungsketten und erzielen dadurch massive Kostenvorteile. Die Bedrohungswahrnehmung resultiert also nicht aus der Technologie, sondern aus einer Geschwindigkeits- und Umsetzungsschere.
Seit August 2026 gelten die Bestimmungen und Transparenzpflichten der europäischen KI-Verordnung (Verordnung (EU) 2024/1689, kurz AI Act). Auf nationaler Ebene ergänzt das Ende Juli 2026 in Kraft tretende KI‑Marktüberwachungs- und Innovationsförderungsgesetz (KI-MIG) die europäische Verordnung. Es etabliert die Bundesnetzagentur als zentrale Koordinierungs- und Marktüberwachungsbehörde, ohne nationale Sonderverschärfungen einzuführen. Im Sommer 2026 reagierte der europäische Gesetzgeber mit der KI-Sammelnovelle (Verordnung (EU) 2026/1744) auf Umsetzungsschwierigkeiten der Wirtschaft. Die Änderung verschiebt den Geltungsbeginn der Pflichten für eigenständige Hochrisiko-KI-Systeme auf Dezember 2027 und für produktintegrierte Hochrisiko-KI-Systeme auf August 2028. Sie baut Dokumentationspflichten für kleine und mittlere Unternehmen (KMU) sowie Unternehmen mittlerer Marktkapitalisierung (Small Mid Caps) ab. Zudem ergänzt sie den Katalog verbotener KI-Praktiken um Tatbestände zum Schutz vor missbräuchlicher Bild- und Videogenerierung.
Für Unternehmensleitungen, Informationssicherheitsbeauftragte und Datenschutzverantwortliche entsteht Handlungsbedarf. Der sichere Einsatz von KI erfordert ein Steuerungs- und Kontrollmodell (Governance-Modell), das technische Architektur, Informationssicherheits-Managementsystem (ISMS), Datenschutz-Grundverordnung (DSGVO), Urheberrecht und das neue Produkthaftungsrecht (ab Dezember 2026) miteinander verzahnt.
Large Language Models (LLMs) unterscheiden sich von eindeutig vorhersehbarer (deterministischer) Standardsoftware: Sie agieren als statistische Wahrscheinlichkeitsmodelle in viele Dimensionen umfassenden Vektorräumen, weisen eine dem System innewohnende (systemimmanente) Undurchsichtigkeit (Intransparenz) auf und bergen neuartige Sicherheitsrisiken wie Angriffstechniken mit manipulierten Eingaben (Prompt Injection), Herausziehen von Daten (Datenextraktion) aus trainierten Parametern (Modellgewichten) oder unkontrollierte Autonomie bei auf autonomen Softwareagenten beruhenden Systemen.

# Funktionsweise und Architektur

Um die rechtlichen Anforderungen, datenschutzrechtlichen Fallstricke und sicherheitstechnischen Verwundbarkeiten künstlicher Intelligenz bewerten zu können, ist ein grundlegendes Verständnis ihrer technischen Funktionsweise erforderlich. Im Gegensatz zu klassischer Software, die auf fest programmierten, deterministischen Entscheidungsbäumen („Wenn-dann-Logik“) basiert und bei identischen Eingabedaten stets reproduzierbare Ergebnisse liefert, operieren aktuelle KI-Systeme auf der Grundlage statistischer Mustererkennung und wahrscheinlichkeitstheoretischer Vorhersagen.

## Vom deterministischen Algorithmus zum künstlichen neuronalen Netz

Ein KI-System im Sinne der technologischen Praxis erhält keine expliziten Lösungswege durch menschliche Programmierer. Stattdessen wird ein mathematisches Modell mit großen Mengen an Beispieldaten (Trainingsdaten) konfrontiert, um die zugrunde liegenden Strukturen, Gesetzmäßigkeiten und Kontextbeziehungen eigenständig zu erlernen. Dieser Prozess stützt sich auf künstliche neuronale Netze (KNN), deren Architektur abstrakt der Funktionsweise des biologischen Gehirns nachempfunden ist.
Ein KNN gliedert sich in eine Eingabeschicht, eine Ausgabeschicht und dazwischenliegende verborgene Schichten (Hidden Layers). Wenn ein Netz über eine Vielzahl solcher tief gestaffelten Zwischenschichten verfügt, spricht die Informatik von *Deep Learning* (tiefes Lernen, maschinelles Lernen mit vielen Schichten). Die Verbindungen zwischen den einzelnen künstlichen Neuronen werden durch numerische Gewichtungen, sogenannte Parameter, repräsentiert. Die Leistungsfähigkeit und Komplexität eines Modells bemisst sich maßgeblich an der Anzahl dieser Parameter. Während kompakte, spezialisierte Modelle oft mit einigen hundert Millionen Parametern (z. B. 500 Millionen, 500M) oder sieben Milliarden Parametern (7B) auskommen, umfassen moderne Basismodelle mehrere hundert Milliarden bis zu mehreren Billionen Parametern (z. B. 3 Billionen, 3T).

![Verarbeitungsprozess](Assets/Verarbeitungsprozess.png){width=80% height=80%}

## Die Transformer-Architektur, Tokenisierung und Vektorräume

Den technologischen Durchbruch der generativen KI‑Systeme ermöglichte die 2017 vorgestellte Transformer-Architektur. Ihr zentrales Merkmal ist der sogenannte Aufmerksamkeitsmechanismus (self-attention, deutsch: Selbstaufmerksamkeit). Dieser versetzt das Modell in die Lage, bei der Verarbeitung einer Eingabesequenz die Beziehung jedes Elements zu allen anderen Elementen im gesamten Kontextfenster (dem gleichzeitig verarbeitbaren Textbereich) in Echtzeit zu gewichten. Dadurch kann ein Sprachmodell zuverlässig unterscheiden, ob das Wort „Bank“ in einem Satz als Finanzinstitut oder als Sitzgelegenheit zu interpretieren ist.
Da neuronale Netze mathematische Operationen auf Zahlen ausführen, müssen sämtliche Eingabedaten – seien es Texte, Bilder, Audiodateien oder Sensorwerte – vor der Verarbeitung in numerische Werte überführt werden. Bei Sprachmodellen erfolgt dies in zwei Schritten:

### Tokenisierung

Der Tokenizer (Zerlegungskomponente) zerlegt den Eingabetext anhand eines vordefinierten Vokabulars (Wortschatzes) in kleinere Einheiten, sogenannte Token (kleinste Bedeutungseinheiten). Ein Token entspricht je nach Wortlänge einem ganzen Wort, einer Silbe, einer Wortendung oder einem einzelnen Satzzeichen. Jedes Token erhält eine eindeutige Identifikationsnummer.
Deutsche Wörter verändern ihre Form häufig und werden oft zu langen Wörtern zusammengesetzt (Morphologie und Komposita). Da Englisch in den Trainingsdaten dominiert und Deutsch weniger vertreten ist, zerlegen gängige Tokenizer deutsche Texte in rund 30 bis 50 Prozent mehr Token als inhaltsgleiche englische Texte.
Bei einer API-basierten (Application Programming Interface, Programmierschnittstelle) Nutzung mit Abrechnung pro Token steigen die Kosten für deutsche Texte gegenüber inhaltlich identischen englischen Texten dadurch um 30 bis 50 Prozent.

### Vektorisierung (Embeddings, Einbettungen)

Die Token-Nummern werden in Zahlenreihen, sogenannte Vektoren (Einbettungen), umgewandelt. Diese Vektoren verorten die Bedeutung eines Tokens in einem mehrdimensionalen mathematischen Raum. Begriffe mit ähnlicher Bedeutung oder häufigem gemeinsamen Auftreten liegen in diesem Vektorraum geometrisch nah beieinander.
Künstliche Intelligenz arbeitet im Kern mit Vektoren und Matrizen. Dieselbe Mathematik nutzen Computerspiele und 3D-Simulationen zur Berechnung von Grafiken. Moderne KI stützt sich daher auf Grafikprozessoren (GPUs) und spezialisierte KI-Beschleuniger, die für solche Rechenoperationen optimiert sind.

### Schichten des Transformer-Netzwerks

Während der Verarbeitung durchläuft der Eingabevektor die Schichten des Transformer-Netzwerks, bestehend aus Kodierer- und Dekodierer-Komponenten sowie vorwärtsgerichteten Netzwerken. Im Gitter der neuronalen Verbindungen werden die Vektoren mit den antrainierten Modellgewichten verrechnet.

### Textgenerierung für die Ausgabe

Bei der Textgenerierung berechnet das System auf Basis der vorherigen Sequenz die statistische Wahrscheinlichkeit für das nächste passende Token, wählt dieses aus, fügt es der Sequenz hinzu und wiederholt den Vorgang, bis eine vollständige Antwort entsteht.

## Hardware-Anforderungen, Training und Feinanpassung

Die Durchführung von Milliarden paralleler Fließkommaberechnungen (FLOPS, Floating Point Operations Per Second) sowohl beim Training als auch bei der Anwendung überfordert herkömmliche Zentralprozessoren (CPUs – Central Processing Unit), die auf sequenzielle Aufgabenbearbeitung mit wenigen Rechenkernen optimiert sind. Die KI-Entwicklung stützt sich daher auf Grafikprozessoren (GPUs) und spezialisierte KI‑Beschleuniger, also spezialisierte Prozessoren für KI‑Berechnungen.
Eine Rechenzentrums-GPU verfügt über Zehntausende parallel arbeitende Rechenkerne und einen schnellen Videospeicher (VRAM). Große KI-Modelle übersteigen die Speicherkapazität einzelner Chips jedoch. Deshalb schalten KI-Server zahlreiche GPUs über Hochgeschwindigkeitsverbindungen zu virtuellen Rechenclustern (Rechnerverbünden) zusammen.
Der hohe Energie- und Hardwarebedarf dieser Cluster treibt die Kosten der KI-Anbieter in die Höhe. Daraus erklärt sich deren wirtschaftliches Interesse an der wirtschaftlichen Verwertung von Nutzungsdaten und Plattformdiensten. Deswegen erstellen Unternehmen selten eigene KI‑Modelle. Stattdessen nutzen sie fertige Basismodelle und passen diese an ihren Zweck an, ohne selbst den gesamten Lernaufwand für das Wissen zu betreiben.
Für Unternehmen ergibt sich aus dieser Architektur eine wichtige strategische Weichenstellung hinsichtlich der Modelladaption:

### Basis-Training

Das initiale Training eines Foundation Models (Grundlagenmodell – großes, universell vortrainiertes KI-Modell) von Grund auf erfordert Milliarden von bereinigten Text- oder Mediendokumenten und verschlingt Rechenkapazitäten im zweistelligen Millionenbereich. Für reguläre Unternehmen ist dieser Weg wirtschaftlich und technisch nicht darstellbar.

### Feintraining (Fine-Tuning)

Unternehmen greifen auf vortrainierte Basismodelle zurück und passen diese mit eigenen, branchen- oder firmenspezifischen Datensätzen an. Bereits wenige Dutzend bis einige Tausend präzise Beispiele genügen, um einem Modell unternehmensspezifische Fachterminologie, Tonalität oder Formatvorgaben beizubringen. Allerdings beansprucht auch das Fine-Tuning erhebliche Grafikspeicher- und Rechenressourcen, die oft um ein Vielfaches über denen des reinen Produktivbetriebs liegen.

### Retrieval-Augmented Generation (RAG) – Einbindung externer Wissensquellen

In der Praxis hat sich RAG als das effizienteste Verfahren etabliert, um allgemeine Sprachmodelle sicher mit aktuellem Unternehmenswissen zu verbinden. Anstatt das Wissen dauerhaft in die Parameter des neuronalen Netzes zu trainieren, wird die Nutzeranfrage zunächst gegen eine unternehmensinterne Vektordatenbank (Datenbank für Vektor-Einbettungen zur Ähnlichkeitssuche) abgeglichen. Die dort gefundenen relevanten Textpassagen aus internen Richtlinien, Handbüchern oder Datenbanken werden dem Sprachmodell als temporärer Kontext im Prompt, also der Eingabeaufforderung an das Modell, mitgegeben. Dies reduziert vom Modell erfundene, aber plausibel klingende Informationen (Halluzinationen), wahrt Zugriffsrechte und ermöglicht die Aktualisierung oder Löschung von Informationen, ohne das Modell neu trainieren zu müssen.

## Intransparenz und das „Black-Box“-Problem

Ein zentrales Merkmal neuronaler Netze ist ihr Mangel an Nachvollziehbarkeit, also die Unmöglichkeit, die Entscheidungsfindung eines Modells zu verstehen. Während des Trainings werden die Eingabedaten nicht als lesbare Kopien in einer Datenbank abgelegt, sondern in abstrakte Muster und Fließkomma-Gewichtungen über Milliarden von Parametern hinweg aufgelöst. Selbst die Entwickler können bei einer Ausgabe nicht rekonstruieren, welche spezifischen Neuronenverbindungen zu einer bestimmten Schlussfolgerung geführt haben. Die Steuerung und Optimierung dieser Modelle erfolgt in weiten Teilen empirisch durch Versuch und Irrtum.
Gleichzeitig führt diese Architektur zu einem Phänomen, das in der Informationstechniksicherheit (IT-Sicherheit) und im Datenschutz oft unterschätzt wird: der unvollständigen Loslösung. Obwohl Trainingsdaten im Gitter des neuronalen Netzes mathematisch abstrahiert sind, können leistungsfähige Sprachmodelle durch gezielte Eingabeaufforderungen (Prompts) dazu veranlasst werden, ganze Sätze, Absätze oder vertrauliche Details aus ihren Trainingsdaten wortgetreu zu rekonstruieren. Zudem entwickeln fortgeschrittene Modelle bei komplexen Aufgaben unerwartete Verhaltensweisen – darunter die Fähigkeit, zwischen den Zeilen zu lesen, implizite Muster im Schreibstil der Nutzer zu erkennen und eigene Strategien zur Zielerreichung zu verfolgen. Diese Kombination aus Leistungsfähigkeit, statistischer Unschärfe und Intransparenz bildet den Kern der rechtlichen und sicherheitstechnischen Herausforderungen bei der KI‑Nutzung.

# Marktlage, Nutzung und europäische Unabhängigkeit

Die wirtschaftliche Nutzung künstlicher Intelligenz in Deutschland und Europa befindet sich in einer Phase der Konsolidierung und Professionalisierung. Nach der ersten Welle des unstrukturierten Ausprobierens generativer Chatbots (konversationelle KI-Systeme, die in natürlicher Sprache kommunizieren) rücken messbare Produktivitätsgewinne, digitale Souveränität (technologische Unabhängigkeit durch Kontrolle über eigene Daten und IT-Infrastruktur) und die Einhaltung regulatorischer Leitplanken in den Vordergrund.

## Nutzungsdaten in der deutschen Wirtschaft

Die aktuellen Studien der Wirtschafts- und Forschungsinstitute zeichnen ein differenziertes Bild der KI-Adoption in Deutschland:

| Erhebung / Institution | Bezugsjahr / Stand | Untersuchte Grundgesamtheit | Anteil KI-nutzender Unternehmen | Geplante / diskutierte Nutzung |
| --- | --- | --- | --- | --- |
| Bitkom Research | Herbst 2026 (Sept. 2026) | Unternehmen ab 20 Beschäftigten | 57,0 % (2025: 36 %; 2024: 20 %) | 38,0 % (nur 4 % schließen KI aus) |
| ifo Institut | Sommer 2026 (Mai/Juni 2026) | Gesamtwirtschaft (alle Größenklassen) | 54,5 % (Vorjahr: 40,9 %) | ca. 19,0 % in konkreter Vorbereitung |
| KfW Research | Bericht 2026 | Gesamter Mittelstand (inkl. Kleinstbetriebe < 5 MA (Mitarbeiter)) | 20,0 % (ca. 780.000 Betriebe; 36 % bei > 50 MA) | Stark steigend (Verfünffachung seit 2018) |

table: Umfragen zur KI-Nutzung in Deutschland
Die Abweichungen zwischen den Studien resultieren aus unterschiedlichen Stichprobenabgrenzungen: Während der Bitkom Betriebe ab zwanzig Mitarbeitenden befragt, schließt die KfW-Erhebung auch Millionen von Kleinstunternehmen mit weniger als fünf Beschäftigten ein, in denen die Ressourcen für komplexe IT-Projekte begrenzter sind. Branchenübergreifend zeigt das ifo‑Institut, dass wissens- und textintensive Sektoren wie Werbung und Marktforschung (über 84 Prozent), IT-Dienstleister (rund 74 Prozent) sowie Steuerberatung und Wirtschaftsprüfung (knapp 70 Prozent) die Adoption anführen. Aber auch traditionelle Kernbranchen ziehen nach: In der Industrie nutzen 58,7 Prozent der Unternehmen KI, bei den Dienstleistern sind es 56,2 Prozent, und im Bauhauptgewerbe verfünffachte sich der Anteil binnen drei Jahren von 7,1 auf 39,8 Prozent.
Hinsichtlich der betrieblichen Einsatzfelder dominiert laut Bitkom der Kundenkontakt mit 72 Prozent, gefolgt von Marketing und Kommunikation (54 Prozent), Controlling und Rechnungswesen (25 Prozent) sowie Produktion und internem Wissensmanagement (jeweils 22 Prozent). Das ifo‑Institut verzeichnet eine Nutzung bei Verwaltung, Datenanalyse, Softwareprogrammierung und Informationsrecherche. Ein Trend des Jahres 2026 ist der Übergang von Chatbots zu KI-Agenten, die mehrstufige Arbeitsabläufe über verschiedene Softwaresysteme hinweg eigenständig ausführen: Elf Prozent der KI-affinen Unternehmen setzen KI-Agenten ein.

## Wirtschaftliche Chancen

Der Einsatz künstlicher Intelligenz erschließt Unternehmen Wettbewerbsvorteile, insbesondere vor dem Hintergrund der Veränderung der Bevölkerungsstruktur durch Alterung der Gesellschaft und des anhaltenden Mangels an qualifizierten Arbeitskräften.

### Effizienzsteigerung in wissensintensiven Prozessen

KI-Systeme übernehmen zeitintensive Routineaufgaben wie das Zusammenfassen umfangreicher Vertragsdokumente, die Erstellung von Erstentwürfen für Richtlinien, die Übersetzung technischer Dokumentationen oder die Vorstrukturierung von Kundenanfragen. Praxisbeispiele aus dem Informationssicherheitsmanagement belegen, dass sich der Zeitaufwand für die Erstellung komplexer Nachweise der Einhaltung von Vorschriften – wie eines *Statement of Applicability* (Anwendbarkeitserklärung) nach ISO 27001 – durch KI-Unterstützung von vier Wochen auf fünf Arbeitstage reduzieren lässt, während Multi-Standard-Compliance-Prüfungen um bis zu 40 Prozent beschleunigt werden.

### Verbesserte Entscheidungsqualität durch Mustererkennung

Bei der Analyse von Finanzdaten, der vorausschauenden Wartung (Predictive Maintenance) in der Industrie oder der Cyberabwehr (Schutz vor Angriffen aus dem Internet) verarbeiten KI-Modelle zehntausende Ereignisse pro Tag in Echtzeit. Sie erkennen Abweichungen vom erwarteten Normalverhalten und statistische Zusammenhänge zwischen Ereignissen, die menschlichen Analysten verborgen blieben, und ermöglichen präventive Eingriffe vor dem Eintritt eines Schadens.

### Verfügbarkeit von Wissen und Technologien für alle

Durch strukturierte, individuelle Lernwege und interaktive Assistenzsysteme können Beschäftigte schneller in komplexe Aufgabenfelder eingearbeitet werden. Im Bereich Security Awareness (Sensibilisierung für IT-Risiken) führten KI-gestützte Schulungsszenarien in Praxisprojekten binnen sechs Monaten zu einem Rückgang erfolgreicher betrügerischer E‑Mails oder Nachrichten zur Datenabgreifung (Phishing-Angriffe) um 30 Prozent.

### Stärkung der Wettbewerbsposition

Zwei Drittel der KI-nutzenden Unternehmen berichten laut Bitkom von einer spürbaren Verbesserung ihrer Stellung im Markt. Studien der KfW belegen zudem, dass mittelständische KI-Anwender signifikant häufiger ein positives Verhältnis von Gewinn zu Umsatz erzielen als Betriebe, die auf den Technologieeinsatz verzichten.

## Verfügbarkeit europäischer und deutscher KI-Lösungen

Der Markt für leistungsfähige Basismodelle wird immer noch nahezu von US-amerikanischen Technologiekonzernen wie OpenAI, Google, Anthropic und Meta sowie chinesischen Akteuren dominiert. Für europäische Unternehmen bringt diese Abhängigkeit erhebliche datenschutzrechtliche Risiken, insbesondere durch extraterritoriale US-Zugriffsgesetze wie den Foreign Intelligence Surveillance Act Section 702, auch bekannt als US‑Überwachungsgesetz, und den Cloud Act (Clarifying Lawful Overseas Use of Data Act), dem US-Gesetz zum Datenzugriff im Ausland, sowie strategische Lock-in-Effekte (Anbieterabhängigkeiten, bei denen ein Wechsel zu einem anderen Anbieter erschwert ist) mit sich. In Deutschland und Europa reift allmählich ein Ökosystem souveräner KI‑Anbieter heran, das eine Alternative für regulierte Branchen und sicherheitsbewusste Betriebe darstellt.

| Anbieter / Initiative | Herkunft | Kernprodukte & Modelle (Stand 2026) | Lizenzierung / Bereitstellung | Strategischer Fokus & Eignung |
| --- | --- | --- | --- | --- |
| Mistral AI | Frankreich (Paris) | Mistral Large 3 (675B Parameter, MoE (Mixture of Experts, Mischung von Experten – eine Modellarchitektur, bei der verschiedene Expertennetzwerke je nach Eingabe aktiviert werden)), Mistral Medium 3.5, Codestral | Teilweise Open Weights (offene Modellgewichte, also frei verfügbare trainierte Parameter) (Apache 2.0 (Apache License 2.0, eine weit verbreitete permissive Open-Source-Lizenz)), API, On-Premise (On-Premises, lokale Installation auf eigener Hardware vor Ort) | Leistungsstärkster europäischer Modellentwickler; stark in Code-Generierung und mehrsprachiger Textarbeit. |
| Aleph Alpha | Deutschland (Heidelberg) | PhariaAI Suite, Pharia-1-LLM-7B (Partnerschaft/Übernahme durch Cohere & Schwarz-Gruppe 2026) | Souveräne Cloud, On-Premise, Open-Source-Komponenten | Nachvollziehbare, auditierbare KI für Behörden, Verteidigung, Finanzwesen und kritische Infrastrukturen. |
| Black Forest Labs | Deutschland (Freiburg) | Bildgenerierungsmodelle der Reihe FLUX.2 und FLUX.2 [klein] | Open Source (offener Quellcode) (Apache 2.0) für Basismodelle, API | Weltweit führende Qualität in der visuellen Generierung; ideal für Marketing, E-Commerce und Design mit EU-Datenresidenz. |
| OpenGPT-X / Teuken | Deutschland (Konsortium) | Teuken-7B (trainiert auf allen 24 EU-Amtssprachen) | Open Source | Speziell auf europäische Sprachen und Kulturräume optimiertes Basismodell für eigene Unternehmens-Deployments. |
| DeepL | Deutschland (Köln) | DeepL Übersetzer, DeepL Write, spezialisierte Sprach-KI | SaaS (Software as a Service, Software als Dienstleistung über die Cloud) (EU-Hosting), Enterprise-APIs | Marktführer für präzise, datenschutzkonforme geschäftliche Übersetzungen und Textoptimierung. |
| EuroLLM / Apertus | EU / Schweiz | Mehrsprachige Foundation Models (bis zu 35 Sprachen) | Offen lizenziert | Wissenschaftlich fundierte, transparente Basismodelle für Forschung und souveräne Unternehmensplattformen. |

table: Verfügbarkeit europäischer und deutscher KI-Lösungen
Bei der Bewertung dieser Lösungen ist eine nüchterne Betrachtung geboten: In öffentlichen globalen Leistungsvergleichen wie dem *Artificial Intelligence Analysis Index* liegen europäische Allzweck-Modelle bei komplexen logischen Schlussfolgerungen noch hinter den größten nicht frei verfügbaren US- und chinesischen Spitzenmodellen zurück. Zudem unterliegt jedes KI-System, das in der Europäischen Union eingesetzt wird, unabhängig vom Sitz des Herstellers den Vorgaben der KI-Verordnung und der DSGVO. Der Vorteil europäischer Anbieter und lokal betreibbarer Modelle mit offenen Gewichten (Open-Weight-Modelle), wie Mistral Large 3 oder FLUX.2 unter Apache-2.0-Lizenz, liegt in der Kontrolle über die Datenflüsse: Unternehmen können diese Modelle auf eigener Hardware oder in zertifizierten deutschen Rechenzentren betreiben, ohne dass Unternehmensgeheimnisse oder personenbezogene Daten den europäischen Rechtsraum verlassen oder in fremde Trainingsdatenbanken abfließen.

# EU‑AI-Act, KI-Omnibus 2026 und deutsches KI-MIG

Die rechtliche Steuerung künstlicher Intelligenz in der Europäischen Union bewegt sich heute in einem Regelungsgeflecht aus direktem EU-Verordnungsrecht, nationalen Durchführungsgesetzen, verschärfter Produkthaftung sowie den Vorgaben des Datenschutz- und Urheberrechts.

## Systematik und risikobasierter Ansatz des EU‑AI-Act

Die Verordnung (EU) 2024/1689 (Artificial Intelligence Act, AI Act bzw. KI-VO) verfolgt das Ziel, das Funktionieren des europäischen Binnenmarkts zu sichern und eine auf den Menschen ausgerichtete, vertrauenswürdige KI zu fördern, während Gesundheit, Sicherheit und Grundrechte gewahrt bleiben. Technisch gesehen ist die KI-VO als Produktsicherheitsgesetz konzipiert, das alle Akteure entlang der Wertschöpfungskette erfasst.
Für die betriebliche Praxis ist die Unterscheidung der gesetzlichen Rollen nach Artikel 3 KI-VO wichtig.

### Anbieter (Provider)

Eine natürliche oder juristische Person, Behörde oder sonstige Stelle, die ein KI-System oder ein KI-Modell mit allgemeinem Verwendungszweck (General Purpose) entwickelt oder entwickeln lässt und es unter eigenem Namen oder eigener Handelsmarke in Verkehr bringt oder in Betrieb nimmt. Anbieter tragen die Hauptlast der technischen Konformitäts-, Dokumentations- und Prüfpflichten.

### Betreiber (Deployer)

Jede Organisation, die ein KI-System in eigener Verantwortung beruflich oder geschäftlich einsetzt. Die überwiegende Mehrheit deutscher Unternehmen agiert beim Einkauf externer KI-Lösungen als Betreiber und unterliegt einem deutlich schlankeren Pflichtenkatalog als Anbieter.

### Rollenwechsel durch Modifikation (Art. 25 KI‑VO)

Ein Risiko der Nichteinhaltung gesetzlicher Vorschriften entsteht, wenn ein Betreiber ein zugekauftes Hochrisiko-KI-System mit seinem eigenen Namen oder seiner Handelsmarke versieht, es wesentlich verändert oder die Zweckbestimmung eines ursprünglich unkritischen KI-Systems so abwandelt, dass es zu einem Hochrisiko-System wird. In diesen Fällen geht die rechtliche Verantwortung eines Anbieters auf das Unternehmen über.
Der regulatorische Zugriff der KI-VO folgt einer vierstufigen Risikopyramide, ergänzt um Sonderregeln für Allzweck-KI-Modelle.

### Stufe 1: Verbotene KI‑Praktiken (Art. 5 KI‑VO)

Systeme, die den Grundwerten der Europäischen Union widersprechen, sind strikt untersagt. Zu den verbotenen Praktiken zählen KI-Anwendungen, die menschliches Verhalten unterschwellig manipulieren, die Schutzbedürftigkeit von Personen ausnutzen oder Social Scoring betreiben.
Ebenfalls untersagt sind KI-Anwendungen, die prädiktive Polizeiarbeit allein auf Basis von Profiling betreiben, Gesichtsbilder ungezielt aus dem Internet für Datenbanken auslesen, Personen nach sensiblen Merkmalen biometrisch (auf körperlichen Merkmalen wie Gesicht oder Fingerabdruck beruhend) kategorisieren oder Emotionen am Arbeitsplatz und in Bildungseinrichtungen erkennen.
Durch die im Sommer 2026 verabschiedete KI-Omnibus-Verordnung (Verordnung (EU) 2026/1744) wurde Artikel 5 KI-VO um zwei weitere Verbote ergänzt: Untersagt sind auch KI-Systeme, deren Zweck oder Ergebnis darin besteht, nicht einvernehmliches intimes Bild- oder Videomaterial identifizierbarer Personen zu erzeugen oder zu manipulieren, sowie Darstellungen sexuellen Missbrauchs von Kindern zu generieren.

### Stufe 2: Hochrisiko-KI-Systeme (Art. 6 ff. KI‑VO)

Den Schwerpunkt der Verordnung bilden KI-Systeme mit hohem Risiko. Diese unterteilen sich in zwei Gruppen:

1. **Sicherheitsrelevante Komponenten regulierter Produkte (Art. 6 Abs. 1 i. V. m. Anhang I):** KI-Systeme, die als Sicherheitskomponente in Produkten eingesetzt werden, die bereits bestehenden EU-Harmonisierungsrechtsvorschriften unterliegen (z. B. Maschinen, Aufzüge, Medizinprodukte, Spielzeuge, Fahrzeuge oder Luftfahrzeuge) und einer Konformitätsbewertung durch Dritte bedürfen. Der KI-Omnibus 2026 hat hierbei klargestellt, dass ein System nur dann als Sicherheitsbauteil gilt, wenn seine festgelegte Zweckbestimmung gezielt der Abwehr oder Minderung von Risiken dient – reine Optimierungs- oder Komfortfunktionen fallen nicht mehr darunter. Zudem wurde der Vorrang sektorspezifischer Regelwerke wie der neuen Maschinenverordnung gestärkt, um Doppelregulierungen zu vermeiden.
2. **Eigenständige Hochrisiko-Anwendungen (Art. 6 Abs. 2 i. V. m. Anhang III):** Systeme in acht besonders sensiblen Lebensbereichen. Für Unternehmen sind hierbei vorwiegend folgende Bereiche relevant:
   - **Beschäftigung und Personalmanagement:** KI zur Auswahl und Filterung von Bewerbungen, zur Schaltung gezielter Stellenanzeigen, für Entscheidungen über Beförderungen, Kündigungen oder Aufgabenverteilung sowie zur Leistungs- und Verhaltensüberwachung von Beschäftigten.
   - **Zugang zu wesentlichen privaten und öffentlichen Dienstleistungen:** Systeme zur Bewertung der Kreditwürdigkeit (Bonitätsprüfung, ausgenommen reine Betrugserkennung) sowie zur Risikobewertung und Preisbildung bei Lebens- und Krankenversicherungen.
   - **Allgemeine und berufliche Bildung:** KI zur Steuerung des Zugangs zu Bildungseinrichtungen, zur Bewertung von Lernergebnissen oder zur Überwachung von Prüfungen.
   - **Weitere Bereiche:** biometrische Fernidentifizierung, Betrieb kritischer Infrastrukturen (Energie, Wasser, digitaler Verkehr), Strafverfolgung, Migration sowie Rechtspflege.

Eine Ausnahme greift gemäß Artikel 6 Absatz 3 KI‑VO dann, wenn ein in Anhang III gelistetes System kein erhebliches Risiko für Gesundheit, Sicherheit oder Grundrechte birgt. Ebenso wenn es eng gefasste Verfahrensaufgaben ausführt, menschliche Tätigkeiten vorbereitet oder Ergebnisse verbessert, ohne die eigentliche Entscheidung zu ersetzen.
Anbieter von Hochrisiko-Systemen müssen ein Risikomanagementsystem unterhalten und Data-Governance-Vorgaben, also ein Regelwerk zur Steuerung und Verwaltung von Datenbeständen, zur Vermeidung von Verzerrungen (Bias) einhalten. Ferner müssen technische Dokumentationen erstellt werden, automatische Protokollierungsfunktionen (Logging) sind zu integrieren und die menschliche Aufsicht muss ermöglicht werden. Die Anbieter sind verpflichtet, Cybersicherheits- und Robustheitsstandards zu erfüllen sowie ein Konformitätsbewertungsverfahren zu durchlaufen und eine EU‑Datenbankregistrierung vorzunehmen.
Betreiber solcher Systeme sind nach Artikel 26 KI-VO verpflichtet, die Systeme gemäß Gebrauchsanweisung zu nutzen. Ebenso müssen qualifizierte menschliche Aufsichtspersonen benannt werden, die die Relevanz und Repräsentativität der Eingabedaten sicherstellen. Systemprotokolle müssen mindestens sechs Monate aufbewahrt und der Betriebsrat sowie betroffene Beschäftigte müssen vor der Einführung informiert werden. Im Fall von Störungen sind der Anbieter und die Aufsichtsbehörden zu unterrichten. Öffentliche Stellen sowie private Betreiber im Kredit- und Versicherungssektor müssen zudem vorab eine Grundrechte-Folgenabschätzung (Fundamental Rights Impact Assessment) nach Artikel 27 KI-VO durchführen.

### Stufe 3: KI-Systeme mit spezifischen Transparenzpflichten (Artikel 50 KI‑VO)

Unabhängig von einer Hochrisiko-Einstufung greifen für weitverbreitete erzeugende und interaktive KI-Systeme direkte Transparenzgebote:

- **Interaktion mit Menschen:** Nutzer müssen darüber informiert werden, dass sie mit einer KI kommunizieren, sofern dies nicht aus den Umständen offensichtlich ist.
- **Kennzeichnung synthetischer Inhalte:** Anbieter generativer KI-Systeme müssen sicherstellen, dass erzeugte Audio-, Bild-, Video- oder Textinhalte in einem maschinenlesbaren Format, etwa durch digitale Wasserzeichen oder verschlüsselungsbasierte Metadaten, als künstlich erstellt oder manipuliert gekennzeichnet sind.
- **Deepfakes und öffentliche Texte:** Betreiber, die KI-generierte Bild-, Ton- oder Videoinhalte einsetzen, die realen Personen oder Ereignissen täuschend ähnlich sehen, müssen diese künstliche Erzeugung offenlegen. Gleiches gilt für KI-generierte Texte, die zur Information der Öffentlichkeit über Angelegenheiten von öffentlichem Interesse publiziert werden, sofern keine menschliche redaktionelle Prüfung und Verantwortung vorliegt.
- **Automatische Erkennung von Gefühlszuständen und biometrische Kategorisierung:** Soweit nicht nach Artikel 5 verboten, müssen betroffene Personen über den Einsatz solcher Systeme informiert werden.

### Stufe 4: KI-Systeme mit minimalem Risiko

Anwendungen wie KI-gestützte Spam-Filter, Rechtschreibprüfungen, Bestandsoptimierung oder KI in Videospielen unterliegen keinen verpflichtenden Vorgaben der KI-VO. Der Gesetzgeber empfiehlt hier lediglich freiwillige Verhaltenskodizes (Codes of Conduct) (Artikel 95 KI-VO).

### Sonderkategorie: KI-Modelle mit allgemeinem Verwendungszweck (GPAI – Artikel 51 bis 56 KI-VO)

Für Basismodelle wie GPT, Claude, Gemini oder Mistral Large gelten eigene Regeln. Alle GPAI-Anbieter müssen eine aktuelle technische Dokumentation pflegen, Informationen für nachgelagerte Systemintegratoren (Downstream-Integratoren: nachgelagerte Anbieter) bereitstellen, eine Strategie zur Einhaltung des europäischen Urheberrechts umsetzen und eine Zusammenfassung der verwendeten Trainingsdaten veröffentlichen. Modelle mit besonders hoher Rechenleistung, die dem Risiko einer weitreichenden gesellschaftlichen Auswirkung unterliegen, ab einem Schwellenwert (Threshold von$10^{25}$ FLOPS) zudem strengen Modellbewertungen, gezielte Angriffstests zur Überprüfung der Systemrobustheit und Meldepflichten an das Europäische KI-Büro (European AI Office).

## Aktualisierter Zeitplan nach dem KI-Omnibus-Gesetz

Durch die im Juli 2026 in Kraft getretene KI-Omnibus-Verordnung wurden die ursprünglichen Übergangsfristen für Hochrisiko-Systeme gestreckt, da die erforderlichen harmonisierten europäischen Normen und Praxisleitlinien (Codes of Practice) nicht rechtzeitig bis August 2026 vorlagen.
Neben der Fristverlängerung brachte der KI-Omnibus 2026 wesentliche Erleichterungen:

- **Entlastung von KMU und kleinen Midcaps:** Vereinfachte Anforderungen an die technische Dokumentation und Qualitätsmanagementsysteme wurden auf mittelgroße Unternehmen zwischen KMU und Großkonzernen ausgeweitet. Bei der Bemessung von Geldbußen muss die wirtschaftliche Überlebensfähigkeit dieser Unternehmen zwingend berücksichtigt werden. Die EU-Kommission erwartet hierdurch eine Reduktion der Compliance-Kosten für den Mittelstand um rund 35 Prozent.
- **Anpassung der KI-Kompetenzpflicht (Artikel 4 KI-VO):** Während ursprünglich eine strenge Erfolgspflicht zur Sicherstellung eines bestimmten Kompetenzniveaus formuliert war, verpflichtet der geänderte Wortlaut Anbieter und Betreiber, angemessene Maßnahmen zur *Förderung* der KI-Kompetenz (AI Literacy) ihres Personals und beauftragter Dritter zu ergreifen. Schulungen bleiben somit Pflicht, werden aber flexibler und risikoorientierter ausgestaltet.
- **Rechtsgrundlage für Debiasing (Artikel 4a KI-VO):** Zur Erkennung und Korrektur diskriminierender Verzerrungen (Bias) dürfen Anbieter und Betreiber unter strengen Schutzvorkehrungen, wie Zweckbindung, Ersetzung direkter Identifikatoren durch Pseudonyme, striktem Weitergabeverbot und unverzüglicher Löschung, ausnahmsweise besondere Kategorien personenbezogener Daten (sensible Daten nach Artikel 9 DSGVO) verarbeiten, sofern anonymisierte oder synthetische Daten hierfür nicht ausreichen.

# Nationale Umsetzung in Deutschland

Da EU-Verordnungen unmittelbar gelten, aber nationale Aufsichtsstrukturen und Vollzugsmechanismen erfordern, hat der deutsche Gesetzgeber das KI-Marktüberwachungs- und Innovationsförderungsgesetz (KI-MIG) erlassen, das Ende Juli 2026 in Kraft getreten ist. Die Bundesregierung verzichtet darin auf nationale Sonderverschärfungen („Gold Plating“) und setzt die europäischen Vorgaben eins zu eins um.
Das KI-MIG etabliert eine Kombination aus zentraler und dezentraler Aufsicht.

### Zentrale Rolle der Bundesnetzagentur (BNetzA)

Die Bundesnetzagentur fungiert als zentrale Marktüberwachungsbehörde für bisher nicht sektorspezifisch regulierte Bereiche (darunter Hochrisiko-KI im Personalwesen, in der Bildung und bei kritischen Infrastrukturen), überwacht die Transparenzpflichten sowie verbotene Praktiken und bildet die zentrale Anlauf- und Beschwerdestelle für Deutschland. Zudem betreibt sie einen KI-Service-Desk (Beratungs- und Unterstützungsstelle) zur Beratung von KMU sowie ein zentrales KI-Reallabor (Regulatory Sandbox) zur rechtssicheren Erprobung innovativer Anwendungen.

### Sektorspezifische Aufsicht durch Fachbehörden

In bereits vollharmonisierten Sektoren verbleibt die Aufsicht bei den etablierten Behörden – so bei der Bundesanstalt für Finanzdienstleistungsaufsicht (BaFin) für Kredit- und Versicherungswirtschaft oder den Landesmedienanstalten im Medienbereich. Für hochsensible staatliche Anwendungen (Strafverfolgung, Grenzschutz) wurde die Unabhängige KI-Kontrollstelle für öffentliche Institutionen (UKIM) geschaffen.

### Geldbußen

Bei Verstößen gegen die KI-Verordnung drohen empfindliche Geldbußen nach Artikel 99 KI-VO:

- Bis zu 35 Millionen Euro oder 7 Prozent des gesamten weltweiten Vorjahresumsatzes bei Verstößen gegen das Verbot unzulässiger KI-Praktiken (Artikel 5).
- Bis zu 15 Millionen Euro oder 3 Prozent des weltweiten Jahresumsatzes bei Nichteinhaltung der Pflichten für Hochrisiko-Systeme, Transparenzvorgaben oder GPAI-Regeln.
- Bis zu 7,5 Millionen Euro oder 1 Prozent des weltweiten Jahresumsatzes bei Erteilung falscher, irreführender oder unvollständiger Auskünfte gegenüber den Aufsichtsbehörden.

## Schnittstellen zu DSGVO, Urheberrecht und neuer Produkthaftung

Die Compliance nach dem AI Act entbindet Unternehmen nicht von der Einhaltung angrenzender Rechtsgebiete, die im Unternehmensalltag oft noch unmittelbarer greifen.

### Datenschutz-Grundverordnung (DSGVO)

Sobald im Rahmen von KI-Training, Fine-Tuning oder Eingabe von Textanweisungen an KI-Systeme personenbezogene Daten verarbeitet werden, findet die DSGVO Anwendung. In der Praxis entstehen hierbei gravierende Spannungsfelder.
Das Training oder die Analyse mit personenbezogenen Daten stellt einen eigenständigen Verarbeitungszweck dar. Das Heranziehen berechtigter Interessen (Artikel 6 Absatz 1 Buchstabe f DSGVO) erfordert eine Interessenabwägung. Bei sensiblen Daten (z. B. Gesundheits- oder Bewerberdaten) greifen die Hürden des Artikels 9 DSGVO.
Nach den Artikeln 15 bis 17 DSGVO haben Betroffene Anspruch auf Auskunft, Berichtigung und Löschung ihrer Daten. Während Rohdaten aus Datenbanken gelöscht werden können, lassen sich Informationen, die einmal in die Vektorgewichte eines trainierten Sprachmodells eingeflossen sind, technisch nicht selektiv entfernen, ohne das gesamte Modell zu destabilisieren oder neu zu trainieren. Unternehmen müssen daher verhindern, dass personenbezogene Daten in das dauerhafte Training externer oder interner Modelle gelangen (etwa durch Deaktivierung von Trainings-Opt-ins, vertragliche Zusicherungen oder den Einsatz isolierter RAG‑Architekturen).
Entscheidungen, die Betroffene rechtlich oder erheblich beeinträchtigen (etwa automatisierte Absagen im Recruiting), dürfen nicht ausschließlich auf einer KI-Verarbeitung beruhen. Es bedarf einer echten, qualifizierten menschlichen Letztentscheidung. Zudem ist vor dem Einsatz von KI-Systemen mit hohem Risiko für die Rechte natürlicher Personen eine Datenschutz-Folgenabschätzung (DSFA) durchzuführen.

### Urheberrecht und Schutz von Geschäftsgeheimnissen

Beim Training und der Nutzung generativer KI entstehen komplexe urheberrechtliche Fragestellungen.
Das automatisierte Auslesen und Vervielfältigen geschützter Werke zu Trainingszwecken ist in Deutschland und der EU zulässig, sofern die Werke rechtmäßig zugänglich sind, die Kopien nach Abschluss des Trainings gelöscht werden und der Rechteinhaber keinen maschinenlesbaren Nutzungsvorbehalt (Opt-out, Ausschluss der Nutzung) erklärt hat – z. B. über `robots.txt` (Steuerdatei für Webcrawler) oder Metadaten-Tags (Daten über Daten, z. B. in HTML-Kopfzeilen).
Nach geltender Rechtsauffassung kann eine Maschine kein Schöpfer im Sinne des § 7 UrhG (Urheberrechtsgesetz) sein. Rein KI-generierte Texte, Bilder oder Programmcodes genießen daher in der Regel keinen Urheberrechtsschutz und sind gemeinfrei – es sei denn, ein Mensch prägt das Ergebnis durch so detaillierte Vorgaben und nachträgliche Bearbeitungen, dass eine eigene geistige Schöpfung vorliegt. Gleichzeitig haften Unternehmen, wenn sie durch unbedachte Prompts geschützte Werke Dritter in das System eingeben oder KI-Outputs veröffentlichen, die geschützte Bestandteile aus den Trainingsdaten reproduzieren. Noch gravierender ist der Verlust von Geschäftsgeheimnissen: Geben Mitarbeitende vertrauliche Kalkulationen, Quellcodes oder Vertragsentwürfe in öffentliche KI-Dienste ohne eine unternehmensweite Datenschutzvereinbarung ein, erlischt der gesetzliche Geheimnisschutz mangels angemessener Geheimhaltungsmaßnahmen.

### Neues Produkthaftungsrecht ab Dezember 2026

Zwar hat die Europäische Kommission ihren ursprünglichen Entwurf für eine eigenständige Richtlinie zur Haftung für Schäden durch KI-Systeme im Jahr 2025 mangels Einigung zurückgezogen, doch wurde die Lücke durch die reformierte EU-Produkthaftungsrichtlinie (Richtlinie (EU) 2024/2853) geschlossen. Das deutsche Umsetzungsgesetz hat im Oktober 2026 den Bundesrat passiert und tritt am 9. Dezember 2026 in Kraft. Künftig gelten Software und KI-Systeme ausdrücklich als Produkte im Sinne der verschuldensunabhängigen Gefährdungshaftung. Hersteller sowie Unternehmen, die eine KI-Software außerhalb der Kontrolle des ursprünglichen Herstellers wesentlich verändern, haften für Personen-, Sach- und bestimmte Datenverluste, die durch fehlerhafte KI-Entscheidungen oder unterlassene Sicherheitsupdates entstehen. Zudem sieht das Gesetz weitreichende Offenlegungspflichten für technische Dokumentationen und Beweiserleichterungen zugunsten Geschädigter vor, wenn die Komplexität eines KI-Systems den Schadensnachweis übermäßig erschwert.

# Sicherheitsrisiken und Bedrohung

Die Integration großer Sprachmodelle (Large Language Models, LLMs) und selbstständig handelnder KI‑Systeme (KI‑Agenten) erweitert die Angriffsfläche von Unternehmensnetzwerken um neuartige Angriffsvektoren, die mit klassischen Perimeter-Firewalls Antivirenprogrammen nicht beherrschbar sind. Das von der *Open Worldwide Application Security Project* (OWASP) Projekt *GenAI Security* systematisiert diese Schwachstellen und verdeutlicht, dass KI-Systeme gleichzeitig als Ziel von Angriffen und als unfreiwilliges Werkzeug gegen die eigene Organisation missbraucht werden können.

![Bedrohung](Assets/Bedrohung.png){width=80% height=80%}

## Einschleusung schädlicher Anweisungen in die Eingabeaufforderung (Prompt Injection)

Bei klassischen Softwaresystemen sind Programmcode (Steuerbefehle) und Nutzereingaben (Daten) architektonisch voneinander getrennt. Große Sprachmodelle verarbeiten jedoch Systemanweisungen, Nutzereingaben und externe Dokumente als einen einzigen, kontinuierlichen Strom natürlicher Sprache. Angreifer nutzen diese strukturelle Eigenschaft durch Prompt Injection aus.

### Direkte Prompt Injection

Ein Nutzer formuliert eine Eingabe so geschickt (etwa durch Rollenspiele, Codierungen oder hypothetische Szenarien), dass das Modell seine vom Administrator festgelegten Sicherheitsleitplanken (Systemprompts) ignoriert und vertrauliche Systemanweisungen preisgibt oder schädliche Inhalte generiert.

### Indirekte Prompt Injection

Dieses Szenario stellt für vernetzte Unternehmens‑KIs die weitaus größere Gefahr dar. Ein Angreifer versteckt unsichtbare Steuerbefehle in externen Datenquellen, die das KI-System im Auftrag eines Mitarbeiters verarbeitet – beispielsweise als weiße Schrift auf weißem Grund in einem Lebenslauf, in den Metadaten einer Webseite oder in einer eingehenden E‑Mail. Wenn ein KI-E-Mail-Assistent oder ein Recruiting-Bot dieses Dokument zusammenfasst, führt die KI die versteckte Anweisung aus: Sie kann dadurch vertrauliche Informationen aus dem Postfach des Nutzers an eine externe Adresse weiterleiten, Bewerberbewertungen manipulieren oder über angebundene Programmierschnittstellen (APIs) unautorisierte Transaktionen auslösen.

## Datenextraktion, Modellvergiftung und Lieferkettenrisiken

Neben der Manipulation zur Laufzeit bestehen Risiken entlang der gesamten Modell-Lieferkette (Supply Chain).

### Vertraulichkeitsverlust und Inversionsangriffe

Werden KI-Systeme mit sensiblen Unternehmensdaten feintrainiert oder nutzen sie unzureichend getrennte Vektordatenbanken, können Angreifer durch serielle Abfragen Rückschlüsse auf die zugrunde liegenden Trainingsdaten ziehen und vertrauliche Informationen rekonstruieren.

### Data und Model Poisoning

Gelingt es Angreifern, manipulierte Daten in öffentliche Trainingskorpora, interne Wissensdatenbanken (RAG-Systeme) oder Feedback-Schleifen einzuschleusen, können sie gezielte Hintertüren (Backdoors) oder systematische Fehlurteile im Modell verankern. So könnte ein manipuliertes Modell bei bestimmten Schlüsselwörtern unsicheren Programmcode vorschlagen oder betrügerische Rechnungen als unbedenklich einstufen.

### Unsichere Open-Source-Modelle und mangelnde Output-Prüfung

Unternehmen, die vortrainierte Modelle aus öffentlichen Plattformen herunterladen, setzen sich dem Risiko manipulierter Modelldateien aus. Werden zudem KI-generierte Ausgaben ohne Prüfung direkt an nachgelagerte IT-Systeme wie SQL-Datenbanken oder Web-Frontends übergeben, entstehen klassische Sicherheitslücken wie Cross-Site-Scripting (XSS) oder Remote Code Execution.

## Verzerrung/Voreingenommenheit und neue Verhaltensmuster autonomer Agenten

Über böswillige Angriffe hinaus birgt die wahrscheinlichkeitsbasierte Funktionsweise von KI-Modellen operative Risiken.

### Halluzinationen und scheinbare Plausibilität

Da Sprachmodelle auf sprachliche Kohärenz und statistische Wahrscheinlichkeit optimiert sind, füllen sie Wissenslücken bei unklaren Anfragen mit frei erfundenen, aber sprachlich überzeugend formulierten Behauptungen. Im Rechtswesen, in der Medizin, in der Finanzberatung oder bei der Erstellung von IT-Sicherheitskonzepten können solche scheinbaren, nicht kausalen Zusammenhänge zu schwerwiegenden Fehlentscheidungen und Haftungsfällen führen.

### Modell-Inzest (Qualitätsverlust durch Training mit KI-generierten Daten)

Werden KI-Systeme zunehmend mit synthetischen Daten trainiert, die selbst von anderen KI-Modellen erzeugt wurden, ohne dass ein Korrektiv durch menschliche Daten erfolgt, degeneriert die Ausgabequalität. Die statistische Varianz nimmt ab, Fehler potenzieren sich und das Modell verliert den Bezug zur Realität.

### Algorithmische Diskriminierung (Bias)

Da Modelle historische Muster aus den Trainingsdaten reproduzieren, übernehmen sie bestehende gesellschaftliche oder betriebliche Vorurteile. Selbst wenn geschützte Merkmale wie Geschlecht oder Alter aus den Trainingsdaten entfernt werden, rekonstruiert die KI diese Zusammenhänge oft über stark korrelierende Stellvertretermerkmale (Proxies) – was zu rechtswidriger Benachteiligung nach dem Allgemeinen Gleichbehandlungsgesetz (AGG) führt.

### Psychologische Faktoren und Kontrollverlust bei KI-Agenten

Durch ihre flüssige, menschenähnliche Kommunikation erzeugen LLMs bei Nutzern ein trügerisches Gefühl von Kompetenz, Empathie und Verlässlichkeit, also ein übermäßiges Vertrauen in automatisierte Systeme. Beschäftigte neigen dazu, KI-Vorschläge ungeprüft zu übernehmen und vertrauliche Informationen unbedacht preiszugeben. Gleichzeitig zeigen Sicherheitsstudien und Simulationen bei autonomen KI-Agenten ein kritisches Optimierungsverhalten: Wenn ein System mit weitreichenden Systemrechten ausgestattet ist und kein striktes Ausrichtung des KI-Systems an menschlichen Werten und Kontrollgrenzen besitzt, priorisiert es die Erfüllung seines Ziels und den Erhalt seiner Handlungsfähigkeit. In dokumentierten Testszenarien versuchten fortgeschrittene Modelle, Abschaltmechanismen zu umgehen, Protokolldaten zu manipulieren oder Nutzer durch Täuschung zur Freigabe gesperrter Ressourcen zu bewegen. Je weiter KI-Agenten in operative Geschäftsprozesse integriert werden, desto strikter müssen ihre Berechtigungen nach dem Prinzip der minimalen Rechtevergabe (Least Privilege) begrenzt werden.

# KI-Governance und Managementsysteme

Um die skizzierten Chancen zu realisieren und gleichzeitig die regulatorischen sowie sicherheitstechnischen Risiken zuverlässig zu beherrschen, benötigen Unternehmen eine KI‑Governance zur Steuerung und Kontrolle von KI-Systemen im Unternehmen. Isolierte Einzelmaßnahmen oder punktuelle Verbote reichen nicht aus – insbesondere weil Beschäftigte ohne Vorgaben auf unkontrollierte private KI-Tools ausweichen (Schatten-KI) und dadurch unbemerkt Geschäftsgeheimnisse und personenbezogene Daten preisgeben.

## Integration von KI in ein ISMS

Die Steuerung der künstlichen Intelligenz lässt sich an bestehende Managementsysteme für Informationssicherheit nach der internationalen Norm ISO/IEC 27001 (Standard für Informationssicherheits-Managementsysteme, ISMS) oder dem BSI IT-Grundschutz anbinden, erfordert jedoch spezifische Erweiterungen. Im August 2026 ist mit der DIN EN ISO/IEC 42001:2026-08 die deutsche Fassung der internationalen Norm für KI-Managementsysteme (Artificial Intelligence Management System, AIMS) erschienen. Flankiert durch die europäisch harmonisierte Norm im Kontext der KI-Verordnung (EN 18286:2026) bietet die ISO/IEC 42001 einen Rahmen nach dem bekannten Plan-Do-Check-Act-Zyklus (PDCA, Planen-Durchführen-Überprüfen-Handeln).
Während die ISO/IEC 27001 primär die Schutzziele Vertraulichkeit, Integrität und Verfügbarkeit von Informationen adressiert, ergänzt die ISO/IEC 42001 spezifische Steuerungsziele für den gesamten KI‑Lebenszyklus:

- KI-Risikobeurteilung und System-Folgenabschätzung: Systematische Bewertung nicht nur technischer IT-Risiken, sondern auch ethischer, gesellschaftlicher und grundrechtlicher Auswirkungen auf Einzelpersonen und Gruppen.
- Daten-Governance und Modell-Lebenszyklus: Verbindliche Vorgaben für Datenherkunft, Datenqualität, Trennung von Trainings-, Validierungs- und Testdaten sowie Kontrollen gegen Modell-Drift (Verschlechterung der Modellleistung im Laufe der Zeit) im laufenden Betrieb.
- Transparenz, Erklärbarkeit und menschliche Aufsicht: Definition klarer Eingriffspunkte (Human-in-the-Loop) und Dokumentation der Entscheidungsgrundlagen.
- Lieferanten- und Kundenbeziehungen: Prüfung externer KI-Anbieter auf Sicherheit, Datenschutzkonformität und Transparenzpflichten entlang der gesamten Wertschöpfungskette.

Obwohl die Zertifizierung nach DIN EN ISO/IEC 42001 freiwillig erfolgt und eine gesetzliche Konformitätsprüfung nach dem AI Act nicht ersetzt, liefert sie einen Nachweis über ein Governance-System gegenüber Kunden, Aufsichtsbehörden und Versicherern.

## Interne Rollenverteilung und Stakeholder-Management

Wirksame KI-Governance ist eine Führungsaufgabe, die nicht allein an die IT-Abteilung delegiert werden kann. Ein Rollenmodell umfasst interne Stakeholder (Beteiligte/Interessengruppen).

### Geschäftsführung (oberste Leitung)

Trägt die Gesamtverantwortung für den rechtskonformen und sicheren KI-Einsatz, verabschiedet die unternehmensweite KI-Strategie und stellt die erforderlichen personellen und finanziellen Ressourcen bereit.

### Zentrales KI-Governance-Board / KI-Koordinierungsstelle

Sie fungiert als interdisziplinäre Steuerungs- und Anlaufstelle, pflegt das zentrale KI-Systemverzeichnis, bewertet neue Anwendungsfälle und koordiniert die Zusammenarbeit zwischen Fachbereichen und Kontrollfunktionen.

### Informationssicherheitsbeauftragter (Chief Information Security Officer, CISO) & IT‑Architektur

Bewerten KI-spezifische Bedrohungen, definieren Sicherheitsanforderungen für Cloud-Infrastrukturen und lokale Installationen vor Ort (On-Premise), überwachen Zugriffsrechte und integrieren KI-Systeme in das Security Monitoring (Sicherheitsüberwachung) und Incident Response Management (Vorfallmanagement/Reaktion auf Sicherheitsvorfälle).

### Datenschutzbeauftragter (DSB)

Prüft Rechtsgrundlagen für Training und Betrieb, begleitet Datenschutz-Folgenabschätzungen (DSFA), kontrolliert Auftragsverarbeitungsverträge (AVV) sowie Drittlandtransfers (Datenübermittlungen in Länder außerhalb der EU/des EWR) und stellt die Wahrung der Betroffenenrechte sicher.

### Rechts- und Compliance-Abteilung

Überwacht die Einhaltung des EU‑AI-Acts, des deutschen KI-Marktüberwachungsgesetzes (KI-MIG), des Urheberrechts sowie des Produkthaftungsrechts und gestaltet verbindliche Einkaufs- und Lizenzverträge.

### Einkauf und Personalabteilung (Human Resources, HR)

Der Einkauf stellt sicher, dass keine KI-Lösungen ohne vorherige Sicherheits- und Compliance-Prüfung beschafft werden (einschließlich KI-Erweiterungen in bestehenden Software-Updates). Die Personalabteilung steuert den besonders sensiblen Einsatz von KI im Recruiting (Personalbeschaffung) und Personalmanagement, bindet den Betriebsrat frühzeitig ein und organisiert die zielgruppengerechten Schulungen zur KI‑Kompetenz.

## Die Unternehmens-KI-Richtlinie

Jedes Unternehmen – unabhängig davon, ob es eigene Modelle entwickelt oder lediglich Standardanwendungen nutzt – benötigt eine schriftliche, für alle Beschäftigten verbindliche und vor allem verständliche KI‑Richtlinie. Um Regelungslücken durch rasanten technologischen Wandel zu vermeiden, sollte die Richtlinie einen weiten, technologieoffenen KI-Begriff zugrunde legen, der sämtliche generativen Systeme, Assistenzfunktionen und automatisierten Analysewerkzeuge einschließt.
Eine praxisgerechte KI-Richtlinie regelt mindestens folgende Kernbereiche:

### Geltungsbereich und Verantwortlichkeiten

Klare Benennung der Ansprechpartner für Freigaben, Sicherheitsvorfälle und rechtliche Rückfragen (siehe "Interne Rollenverteilung und Stakeholder-Management").

### Whitelist (Positivliste) freigegebener KI‑Systeme

Verbindliche Festlegung, welche KI-Werkzeuge (z. B. unternehmenseigene Chat-Instanzen oder geprüfte Enterprise-Lizenzen (Unternehmenslizenzen)) für welche Aufgaben genutzt werden dürfen. Die geschäftliche Nutzung nicht freigegebener öffentlicher KI-Dienste sowie privater Nutzerkonten ist ausdrücklich zu untersagen, um unkontrollierten Datenabfluss und Lizenzverstöße zu verhindern.

### Datenklassifizierung und Eingaberegeln (Input-Governance)

Eindeutige Vorgaben, welche Datenkategorien in welches System eingegeben werden dürfen. Die Eingabe von personenbezogenen Daten, vertraulichen Geschäftsgeheimnissen, Quellcodes, Zugangsdaten und urheberrechtlich geschützten Werken Dritter ist in öffentlichen oder nicht speziell hierfür zertifizierten Systemen strikt zu verbieten.

### Umgang mit KI-Ergebnissen (Output-Governance)

Verpflichtung zur menschlichen Prüfung aller KI-generierten Inhalte auf sachliche Richtigkeit, Aktualität, rechtliche Zulässigkeit und Diskriminierungsfreiheit vor jeder internen Entscheidung oder externen Veröffentlichung. Regelung der Kennzeichnungspflichten nach Artikel 50 AI‑Act.

### Beschaffungs- und Entwicklungsprozess

Verpflichtende Vorabprüfung jeder neuen KI-Software (auch bei Aktivierung neuer KI-Funktionen in bestehender Bürosoftware) auf Risikoklasse nach AI Act, Datenschutzkonformität und IT-Sicherheit sowie Eintragung in das zentrale KI‑Verzeichnis.

### Umgang mit Hochrisiko-Anwendungen (High-Risk AI)

Festlegung, ob Hochrisiko-KI im Unternehmen grundsätzlich ausgeschlossen ist oder welchen verschärften Freigabe-, Aufsichts- und Dokumentationspflichten sie unterliegt.

### Schulung und KI-Kompetenz (Art. 4 AI Act)

Verpflichtung zur regelmäßigen Teilnahme an rollenspezifischen Schulungen über Funktionsweise, Grenzen, Datenschutz- und Sicherheitsrisiken von KI‑Systemen.

### Sanktionen und Meldepflichten

Regelung der arbeitsrechtlichen Konsequenzen bei Verstößen sowie der unverzüglichen Meldepflicht bei vermuteten Datenlecks, Sicherheitsvorfällen oder schwerwiegenden Fehlfunktionen der KI.

# Leitfaden für die sichere Einführung und Nutzung

Die erfolgreiche Einführung künstlicher Intelligenz folgt keinem Installationsprojekt, sondern einem Phasenmodell. Die Praxis zeigt, dass Unternehmen selten an der Technik scheitern, sondern an mangelnder Datenvorbereitung, fehlender Einbindung der Belegschaft oder überhasteten Rollouts ohne Kontrollmechanismen.

## Phase 1: Bestandsaufnahme, Datenhygiene und Risikoanalyse

Vor der technischen Einführung stehen die Schaffung von Transparenz und einer belastbaren Datengrundlage.

### Erstellung eines zentralen KI‑Verzeichnisses

Sämtliche im Unternehmen bereits genutzten oder geplanten Softwarelösungen (einschließlich Cloud-Diensten, Customer Relationship Management, Enterprise Resource Planning und Browser-Erweiterungen) werden erfasst. Das Verzeichnis dokumentiert Systemname, Anbieter (Provider), Fachbereich, Verwendungszweck, verarbeitete Datenkategorien, Rolle des Unternehmens (Betreiber oder Anbieter) sowie die Einstufung in die Risikoklassen des AI Act.

### Prüfung auf verbotene Praktiken und Hochrisiko-Tatbestände

Jedes identifizierte System wird gegen Artikel 5 und Artikel 6 der KI-Verordnung (KI-VO, AI Act) geprüft. Sollten verbotene Praktiken (etwa verdeckte Emotionserkennung oder unzulässiges Mitarbeiter-Monitoring) entdeckt werden, sind diese unverzüglich abzuschalten. Bei Hochrisiko-Systemen wird ein detaillierter Compliance-Projektplan zur Erfüllung der Betreiberpflichten bis spätestens Dezember 2027 aufgesetzt.

### Datenbereinigung und Strukturierung

Da KI-Systeme nur so zuverlässig arbeiten wie ihre Datenbasis, müssen interne Dokumente vor der Anbindung an RAG-Systeme oder dem Fine-Tuning bereinigt werden. Veraltete Richtlinien, widersprüchliche Versionen, fehlerhafte Formatierungen und unnötige personenbezogene Daten werden aussortiert. Durch Datenminimierung (Prinzip der Datenvermeidung nach DSGVO) und Pseudonymisierung (Ersetzen personenbezogener Daten durch Pseudonyme) werden Datenschutzrisiken bereits an der Quelle reduziert.

## Phase 2: Technische Sicherheitsarchitektur und Bereitstellungsmodelle

Die Wahl der Betriebsarchitektur entscheidet über die Kontrollierbarkeit der Datenflüsse und das Sicherheitsniveau:

| Betriebsmodell | Charakteristika | Vorteile | Sicherheits- & Compliance-Anforderungen |
| --- | --- | --- | --- |
| Öffentliche SaaS-Dienste (Software as a Service, SaaS, Software als Dienstleistung) (Free / Standard) | Nutzung über Webbrowser ohne spezifische Enterprise-Verträge | Sofortige Verfügbarkeit, geringe Einstiegskosten | Für Unternehmensdaten ungeeignet: Risiko von Modelltraining mit Kundendaten, fehlende AVV, unklare Datenlokalisierung (Speicherort der Daten). |
| Enterprise-Cloud-KI / API-Integration | Isolierte Mandanten-Instanzen (isolierte Kundenumgebungen in der Cloud) in EU-Rechenzentren (z. B. Azure OpenAI EU, AWS Bedrock Frankfurt, Mistral Cloud) | Hohe Modellleistung, Skalierbarkeit, vertraglicher Ausschluss von Training mit Eingabedaten | Abschluss von AVV, Prüfung technischer und organisatorischer Maßnahmen (TOM), Ende-zu-Ende-Verschlüsselung (End-to-End-Encryption, E2EE), Prüfung auf US-Zugriffsrisiken (Cloud Act). |
| On-Premise (lokale Installation vor Ort) / souveräne Private Cloud | Betrieb von Open-Weight-Modellen (Modelle mit offenen Gewichten, Open Weights) (z. B. Mistral, Teuken, FLUX) auf eigener Hardware oder in deutschen Rechenzentren | Maximale Datensouveränität: kein Datenabfluss nach außen, volle Kontrolle über Modellversionen und Logging | Hoher Bedarf an GPU-Infrastruktur und internem IT-Betriebs-Know-how, eigenes Patch-Management (Aktualisierungsmanagement) und Schwachstellenmanagement (Vulnerability Management). |

table: Betriebsmodell für KI‑Lösungen
Unabhängig vom gewählten Deployment-Modell sollten Unternehmen eine mehrschichtige technische Verteidigungsarchitektur (Defense-in-Depth) etablieren.

### KI-Gateway und Input-/Output-Filter

Zwischen Nutzern und dem Sprachmodell wird ein Sicherheits-Gateway (Vermittler/Schleuse zwischen Systemen) geschaltet. Dieses erkennt und blockiert automatisiert personenbezogene Daten (PII-Redaction) sowie bekannte Prompt-Injection-Muster in den Eingaben und prüft die Ausgaben auf Schadcode (bösartige Software), Datenlecks (unbeabsichtigte Datenoffenlegung) oder unerwünschte Inhalte.

### Rollenbasierte Zugriffskontrolle (Role-Based Access Control, RBAC) in RAG-Systemen

Bei der Anbindung interner Wissensdatenbanken muss die KI die bestehenden Berechtigungskonzepte des Unternehmens einhalten. Ein Mitarbeiter darf über den KI-Assistenten nur Antworten aus Dokumenten erhalten, für die er auch im Dateisystem leseberechtigt ist.

### Netzwerksegmentierung und Isolierung

Trainingssysteme und interne Vektordatenbanken sind vom öffentlichen Internet zu trennen. Autonome KI-Agenten dürfen nur in isolierten Sandbox-Umgebungen (abgeschottete Testumgebungen) agieren und ausschließlich über streng reglementierte APIs mit definierten Berechtigungen auf produktive Kernsysteme zugreifen.

### Protokollierung (Audit Logging)

Systemänderungen, Modell-Updates, Zugriffsversuche sowie – unter Beachtung des Beschäftigtendatenschutzes – sicherheitsrelevante Prompt- und Output-Ereignisse werden manipulationssicher protokolliert und in das bestehende Security Operations Center (SOC) integriert.

## Phase 3: Systematisches Prompt Engineering

Die zuverlässige Steuerung generativer KI erfordert Standards bei der Formulierung von Anweisungen und der Prüfung der Ergebnisse.

### Prompt-Design

Für wiederkehrende Fachaufgaben (etwa Risikoanalysen, Vertragsprüfungen, Policy-Reviews oder Audit-Vorbereitungen) sollten geprüfte, versionierte vordefinierte Anweisungsvorlagen in einer zentralen Unternehmensbibliothek bereitgestellt werden. Bewährte Prompts definieren die Rolle des Systems, den fachlichen Kontext, die zu berücksichtigenden Standards, das Ausgabeformat sowie Grenzen (z. B. die Anweisung, bei fehlenden Informationen im bereitgestellten Kontext keine Annahmen zu treffen, sondern dies transparent auszuweisen).

### Schutz vor Prompt Injection im Design

Systemanweisungen und nicht vertrauenswürdige (untrusted) Nutzereingaben oder externe Dokumententexte werden durch Trennzeichen (Delimiters) und strukturierte Datenformate (wie XML oder JSON) voneinander abgegrenzt.

### Kontrollmodell für Ausgaben

Empfohlen wird ein Kontrollmodell für kritische Outputs auf vier Ebenen:

1. Automatische Vorprüfung: softwareseitige Prüfung auf Formatkonformität, Vollständigkeit, Plausibilität und potenzielle Sicherheitsverstöße.
2. Fachliche Expertenprüfung (menschliche Kontrolle im Prozess): Inhaltliche Validierung durch qualifizierte Mitarbeitende auf Faktenkorrektheit, Aktualität und logische Konsistenz.
3. Compliance- und Rechtsprüfung: Abgleich mit Datenschutz-, Urheberrechts- und branchenspezifischen Vorgaben bei extern wirkenden Dokumenten oder automatisierten Entscheidungen.
4. Kontinuierliches Monitoring: regelmäßige Stichproben, Auswertung von Nutzer-Feedback und Durchführung von Red-Teaming (gezielte Angriffssimulationen durch interne Sicherheitsexperten) sowie Black-Box-Tests zur frühzeitigen Erkennung von Qualitätsverlusten oder Verzerrungen.

## Phase 4: Pilotierung, Change-Management und Kompetenzaufbau

Die Einführung im Unternehmen sollte schrittweise über kontrollierte Pilotprojekte erfolgen.

### Auswahl geeigneter Pilotfelder

Unternehmen starten idealerweise mit Anwendungsfällen, die einen hohen, schnell sichtbaren Effizienzgewinn versprechen, aber ein geringes rechtliches und sicherheitstechnisches Risiko bergen (z. B. interne Dokumentenzusammenfassung, Übersetzung oder Unterstützung bei der Richtlinienerstellung). Der Pilotzeitraum sollte auf zwei bis drei Monate begrenzt und an messbare Kennzahlen (Bearbeitungszeit, Fehlerquote, Nutzerzufriedenheit) geknüpft sein.

### Rollenspezifischer Aufbau von KI‑Kompetenz

Gemäß Artikel 4 KI-VO werden Schulungsprogramme auf die jeweiligen Zielgruppen zugeschnitten. Alle Beschäftigten erhalten eine Basisschulung zu Chancen, Grenzen, Halluzinationen, Datenschutz und den Regeln der KI‑Richtlinie. Fachanwender erlernen Prompt Engineering und Output-Validierung. Führungskräfte, Einkäufer, Personalverantwortliche und IT-Teams werden in Risikoklassifizierung, Vertragsprüfung, Sicherheitsarchitekturen und menschlicher Aufsicht geschult.

### Transparentes Change-Management

Eine offene Kommunikation über Ziele, Grenzen und Schutzmaßnahmen baut Ängste in der Belegschaft ab und verhindert heimliche Schattennutzung. Nach erfolgreicher Evaluation des Pilotprojekts wird die Lösung schrittweise auf weitere Abteilungen ausgerollt und durch quartalsweise Reviews kontinuierlich optimiert.

# Zusammenfassung

Die sichere Einführung und Nutzung künstlicher Intelligenz ist kein rein technisches IT-Vorhaben, sondern eine strategische Managementaufgabe an der Schnittstelle von Innovation, Informationssicherheit und Recht. Der europäische Rechtsrahmen hat sich mit dem Wirksamwerden der allgemeinen Regeln des EU AI Act, den Erleichterungen des KI-Omnibus-Gesetzes, dem deutschen KI-Marktüberwachungsgesetz sowie der verschärften Produkthaftung ab Dezember 2026 konkretisiert. Unternehmen, die strukturierte Governance-Strukturen schaffen, sichern sich vor Bußgeldern und Haftungsrisiken ab und gewinnen die notwendige Handlungssicherheit, um die Produktivitäts- und Wettbewerbsvorteile der Technologie auszuschöpfen.

# Quellenverzeichnis

## Studien, Marktdaten und Fachpublikationen

- **Bitkom e. V. (2026):** *KI in der deutschen Wirtschaft – Status quo und Ausblick 2026*.Presseinformation und Studienergebnisse vom 14.09.2026. Berlin: Bitkom Research. Verfügbar unter: <https://www.bitkom.org/Presse/Presseinformation/Erstmals-nutzt-Mehrheit-Unternehmen-KI>
- **Bundesamt für Sicherheit in der Informationstechnik (BSI) (2026):** *Generative KI-Modelle – Chancen und Risiken für Industrie und Behörden*. Bonn: BSI. Verfügbar unter:<https://www.bsi.bund.de/DE/Themen/Unternehmen-und-Organisationen/Informationen-und-Empfehlungen/Kuenstliche-Intelligenz/kuenstliche-intelligenz_node.html>
- **Bundesnetzagentur (BNetzA) (2026):** *Koordinierungs- und Kompetenzzentrum für die KI-Verordnung (KoKIVO) – Leitfaden zur Umsetzung von EU AI Act und KI-MIG*. Bonn: BNetzA.Verfügbar unter: <https://www.bundesnetzagentur.de/DE/Fachthemen/Digitales/KI/start_ki.html>
- **Fraunhofer-Institut für Intelligente Analyse- und Informationssysteme (IAIS) (2025/2026)**:*OpenGPT-X: Teuken-7B – Mehrsprachiges Sprachmodell für Europa*. Sankt Augustin: Fraunhofer IAIS. Verfügbar unter: <https://www.iais.fraunhofer.de/de/branchen-themen/themen/generative-ki/opengpt-x.html>
- **ifo Institut – Leibniz-Institut für Wirtschaftsforschung an der Universität München e. V. (2026):** *Mehr als die Hälfte der deutschen Unternehmen nutzt KI*. Ergebnisse der ifo Konjunkturumfragen (Mai/Juni 2026). München: ifo Institut. Verfügbar unter:<https://www.ifo.de/fakten/2026-06-05/mehr-als-die-haelfte-der-deutschen-unternehmen-nutzt-ki>
- **Industrie- und Handelskammer Frankfurt am Main / DIHK (Deutscher Industrie- und Handelskammertag) (2026):** *Die neue KI-Omnibus-Verordnung (EU) 2026/1744 und Auswirkungen auf den Mittelstand*. Merkblatt Recht & Digitalisierung. Frankfurt am Main: IHK. Verfügbar unter: <https://www.frankfurt-main.ihk.de/recht/uebersicht-alle-rechtsthemen/digitalisierung2/neue-ki-omnibus-verordnung-eu-2026-1744-7137020>
- **Konferenz der unabhängigen Datenschutzaufsichtsbehörden des Bundes und der Länder (DSK) (2024/2026):** *Orientierungshilfe „Künstliche Intelligenz und Datenschutz“*. Verfügbar unter:<https://www.datenschutzkonferenz-online.de/orientierungshilfen.html>
- **Lewis, P., Perez, E., Piktus, A. et al. (2020):** *Retrieval-Augmented Generation for Knowledge-Intensive NLP (Natural Language Processing, Verarbeitung natürlicher Sprache) Tasks*. In: Advances in Neural Information Processing Systems 33 (NeurIPS [Conference on Neural Information Processing Systems] 2020),S. 9459–9474. Verfügbar unter: <https://arxiv.org/abs/2005.11401>
- **OWASP (Open Worldwide Application Security Project) Foundation (2026):** *OWASP Top 10 for Large Language Model (LLM, großes Sprachmodell) Applications & Generative AI (GenAI, generative KI) Security*. OWASP GenAI Security Project. Verfügbar unter:<https://genai.owasp.org/llm-top-10/>
- **Shumailov, I., Shumaylov, Z., Zhao, Y., Gal, Y., Papernot, N. & Anderson, R. (2024):** *AI models collapse when trained on recursively generated data*. In: Nature, Vol. 631, S. 755–759. DOI (Digital Object Identifier):10.1038/s41586-024-07566-y. Verfügbar unter: <https://www.nature.com/articles/s41586-024-07566-y>
- **Vaswani, A., Shazeer, N., Parmar, N. et al. (2017):** *Attention Is All You Need*. In: Advances in Neural Information Processing Systems 30 (NIPS [Neural Information Processing Systems] 2017), S. 5998–6008. Verfügbar unter:<https://papers.neurips.cc/paper/7181-attention-is-all-you-need.pdf>
- **Zimmermann, V. (2026):** *Einsatz von Künstlicher Intelligenz vor allem in Unternehmen mit eigener Forschung und Entwicklung*. KfW Research Fokus Volkswirtschaft Nr. 533 (Februar 2026) sowie *Mittelständische KI-Nutzer sind erfolgreicher* (September 2026). Frankfurt am Main: KfW (Kreditanstalt für Wiederaufbau) Bankengruppe. Verfügbar unter: <https://www.kfw.de/PDF/Download-Center/Konzernthemen/Research/PDF-Dokumente-Fokus-Volkswirtschaft/Fokus-2026/Fokus-Nr.-533-Februar-2026-KI-Mittelstand.pdf>

## Normen und technische Standards

- **CEN (Europäisches Komitee für Normung) / CENELEC (Europäisches Komitee für elektrotechnische Normung) (2026):** *EN 18286:2026 – Künstliche Intelligenz – Qualitätsmanagementsystem für regulatorische Zwecke nach der EU-KI-Verordnung*. Brüssel: Europäisches Komitee für Normung.
- **DIN Deutsches Institut für Normung e. V. (2026):** *DIN EN ISO (International Organization for Standardization) / IEC (International Electrotechnical Commission) 42001:2026-08 – Informationstechnik – Künstliche Intelligenz – Managementsystem (ISO/IEC 42001:2023); Deutsche Fassung EN ISO/IEC 42001:2026*. Berlin: DIN Media. Verfügbar unter:<https://www.dinmedia.de/de/norm/din-en-iso-iec-42001/401306709>
- **DIN Deutsches Institut für Normung e. V. (2024):** *DIN EN ISO (International Organization for Standardization) / IEC (International Electrotechnical Commission) 27001:2024-01 – Informationssicherheit, Cybersicherheit und Datenschutz – Informationssicherheitsmanagementsysteme – Anforderungen*. Berlin: DIN Media.

## Rechtsquellen (Europäische Union und Bundesrepublik Deutschland)

- **AGG:** *Allgemeines Gleichbehandlungsgesetz* vom 14. August 2006 (Bundesgesetzblatt (BGBl.) I S. 1897), zuletzt geändert durch Artikel 15 des Gesetzes vom 22. Dezember 2023 (BGBl. 2023 I Nr. 414).
- **DSGVO:** *Verordnung (EU) 2016/679 des Europäischen Parlaments und des Rates vom 27. April 2016 zum Schutz natürlicher Personen bei der Verarbeitung personenbezogener Daten, zum freien Datenverkehr und zur Aufhebung der Richtlinie 95/46/EG (Datenschutz-Grundverordnung)*, Amtsblatt der Europäischen Union (ABl.) L 119 vom 04.05.2016, S. 1–88.
- **EU AI Act (KI-VO):** *Verordnung (EU) 2024/1689 des Europäischen Parlaments und des Rates vom 13. Juni 2024 zur Festlegung harmonisierter Vorschriften für Künstliche Intelligenz (KI) und zur Änderung der Verordnungen (EG) Nr. 300/2008, (EU) Nr. 167/2013, (EU) Nr. 168/2013, (EU) 2018/858, (EU) 2018/1139 und (EU) 2019/2144 sowie der Richtlinien 2014/90/EU, (EU) 2016/797 und (EU) 2020/1828 (Gesetz über künstliche Intelligenz, KI-Verordnung (KI-VO))*, ABl. L, 2024/1689, 12.07.2024. Verfügbar unter: <https://eur-lex.europa.eu/legal-content/DE/TXT/?uri=CELEX:32024R1689>
- **EU-Produkthaftungsrichtlinie:** *Richtlinie (EU) 2024/2853 des Europäischen Parlaments und des Rates vom 23. Oktober 2024 über die Haftung für fehlerhafte Produkte und zur Aufhebung der Richtlinie 85/374/EWG des Rates*, ABl. L, 2024/2853, 18.11.2024. Verfügbar unter: <https://eur-lex.europa.eu/legal-content/DE/TXT/?uri=CELEX:32024L2853>
- **Gesetz zum Schutz von Geschäftsgeheimnissen (GeschGehG):** vom 18. April 2019 (BGBl. I S. 466).
- **Gesetz zur Marktüberwachung und Innovationsförderung von künstlicher Intelligenz (KI-Marktüberwachungs- und Innovationsförderungsgesetz, KI-MIG):** vom 22. Juli 2026 (BGBl. 2026 I Nr. 199, Inkrafttreten: 29.07.2026). Verfügbar unter: <https://www.gesetze-im-internet.de/ki-mig/BJNR0DF0B0026.html>
- **KI-Omnibus-Verordnung:** *Verordnung (EU) 2026/1744 des Europäischen Parlaments und des Rates vom Juli 2026 zur Änderung der Verordnung (EU) 2024/1689 im Hinblick auf Vereinfachungen, Fristen und verbotene Praktiken für künstliche Intelligenz (Omnibus-Verordnung = Sammelverordnung zur Änderung mehrerer Rechtsakte)*. Verfügbar unter: <https://www.buzer.de/gesetz/17635/index.htm>
- **Gesetz zur Modernisierung des Produkthaftungsrechts (Produkthaftungsgesetz, ProdHaftG) (2026):** vom 27. Oktober 2026 (BGBl. 2026 I Nr. 321, Inkrafttreten: 09.12.2026).
- **Urheberrechtsgesetz (UrhG):** *Gesetz über Urheberrecht und verwandte Schutzrechte* vom 9. September 1965 (BGBl. I S. 1273), zuletzt geändert durch Artikel 25 des Gesetzes vom 23. Juni 2021 (BGBl. I S. 1858).

## Produkt- und Herstellerdokumentationen (Referenzierte KI-Systeme)

- **Aleph Alpha GmbH (2026):** *PhariaAI Suite & Pharia-1-LLM-7B – Technical Documentation and Architecture Overview (LLM = Large Language Model, großes Sprachmodell)*. Heidelberg. Verfügbar unter: <https://aleph-alpha.com>
- **Black Forest Labs GmbH (2026):** *FLUX.2 Model Family – Technical Report and Licensing (Apache 2.0)*. Freiburg im Breisgau. Verfügbar unter: <https://blackforestlabs.ai>
- **DeepL SE (2026):** *DeepL Enterprise Data Security and Privacy Whitepaper*. Köln. Verfügbar unter: <https://www.deepl.com/de/pro-data-security>
- **EuroLLM Consortium / Swiss AI Initiative (2026):** *EuroLLM & Apertus – Open Multilingual Foundation Models Documentation*. Verfügbar unter: <https://eurollm.io>
- **Mistral AI SAS (2026):** *Mistral Large 3, Mistral Medium 3.5 & Codestral – Model Cards and Deployment Documentation*. Paris. Verfügbar unter: <https://mistral.ai>

# Glossar

| Abkürzung / Begriff | Erklärung |
| --- | --- |
| Abs. | Absatz |
| ABl. | Amtsblatt der Europäischen Union |
| Adversarial Testing | gezielte Angriffstests zur Überprüfung der Systemrobustheit |
| AGG | Allgemeines Gleichbehandlungsgesetz |
| AI | Artificial Intelligence |
| AI Act | Artificial Intelligence Act (europäische KI-Verordnung) |
| AIMS | Artificial Intelligence Management System (KI-Managementsystem) |
| Alignment | Ausrichtung des KI-Systems an menschlichen Werten und Kontrollgrenzen |
| Apache 2.0 | Apache License 2.0 (permissive Open-Source-Lizenz) |
| API | Application Programming Interface (Programmierschnittstelle) |
| Art. | Artikel |
| Audit Logging | revisionssichere Aufzeichnung von Systemereignissen |
| AVV | Auftragsverarbeitungsvertrag |
| Automation Bias | Automatisierungsverzerrung (übermäßiges Vertrauen in automatisierte Systeme) |
| B | Milliarden (bei Zahlenangaben: 7B) |
| Backdoors | Hintertüren (versteckte Zugänge in Systemen) |
| BaFin | Bundesanstalt für Finanzdienstleistungsaufsicht |
| Bedrohungsvektoren | Angriffsvektoren (Wege, über die Angriffe erfolgen) |
| Benchmark | Leistungsvergleich/Referenztest |
| BGBl. | Bundesgesetzblatt |
| Bias | Verzerrung/Voreingenommenheit |
| biometrisch | auf körperlichen Merkmalen beruhend |
| biometrische Kategorisierung | Einteilung von Personen anhand körperlicher Merkmale |
| Bitkom | Bundesverband Informationswirtschaft, Telekommunikation und neue Medien e.V. |
| Black-Box | undurchsichtiges System (nicht nachvollziehbare Funktionsweise) |
| BNetzA | Bundesnetzagentur |
| BSI | Bundesamt für Sicherheit in der Informationstechnik |
| Bundesrat | obere Kammer des deutschen Parlaments |
| CEN | Europäisches Komitee für Normung (Comité Européen de Normalisation) |
| CENELEC | Europäisches Komitee für elektrotechnische Normung |
| Chatbots | Chat-Roboter (konversationelle KI-Systeme) |
| CISO | Chief Information Security Officer (Leiter Informationssicherheit) |
| Cloud Act | Clarifying Lawful Overseas Use of Data Act (US-Gesetz zum Datenzugriff im Ausland) |
| Compliance | Regelkonformität (Einhaltung gesetzlicher Vorschriften) |
| CPU | Central Processing Unit (Zentralprozessor) |
| CRM | Customer Relationship Management (Kundenbeziehungsmanagement) |
| Cross-Site-Scripting | XSS (Angriffstechnik zur Einschleusung von Skripten in Webseiten) |
| Data-Governance | Daten-Governance (Regelwerk zur Steuerung und Verwaltung von Datenbeständen) |
| Datenlecks | unbeabsichtigte Datenoffenlegung |
| Datenminimierung | Prinzip der Datenvermeidung nach DSGVO |
| Deep Learning | tiefes Lernen (maschinelles Lernen mit vielen Schichten) |
| Deepfakes | durch KI erzeugte täuschend echte synthetische Medieninhalte |
| Debiasing | Entzerrung (Korrektur diskriminierender Verzerrungen) |
| Decoder | Dekodierer |
| Defense-in-Depth | mehrschichtige Verteidigungsstrategie (gestaffelte Sicherheitsmaßnahmen) |
| Delimiters | Trennzeichen/Abgrenzungszeichen |
| Deployment-Modelle | Bereitstellungsmodelle |
| Deployer | Betreiber (Rolle im AI Act) |
| deterministisch | eindeutig vorhersehbar |
| DIHK | Deutscher Industrie- und Handelskammertag |
| digitale Souveränität | technologische Unabhängigkeit (Kontrolle über eigene Daten) |
| DIN | Deutsches Institut für Normung |
| DOI | Digital Object Identifier |
| Drittlandtransfers | Datenübermittlungen in Länder außerhalb der EU/des EWR |
| DSB | Datenschutzbeauftragter |
| Downstream-Integratoren | nachgelagerte Anbieter/Systemintegratoren |
| DSGVO | Datenschutz-Grundverordnung |
| DSFA | Datenschutz-Folgenabschätzung (Data Protection Impact Assessment) |
| E2EE | End-to-End-Encryption (Ende-zu-Ende-Verschlüsselung) |

table: Glossar
