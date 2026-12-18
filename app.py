"""AI-Powered Semantic Search with Live X Data.

Semantic search over live X posts (with an offline fallback corpus) using
Sentence-BERT embeddings and a FAISS vector index.

Companion code for the IEEE ICIDCA 2025 conference paper:
"Semantic Information Retrieval using Transformer-based Embeddings and
Vector Similarity Search" (DOI: 10.1109/ICIDCA66325.2025.11280585).

Credentials are read from environment variables only:
X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_TOKEN_SECRET, X_BEARER_TOKEN.
Without them the app runs on the bundled fallback corpus.
"""
import os
import urllib.parse

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim Sentence-BERT embeddings

# Fallback corpus used when the X API is unavailable / rate-limited.
FALLBACK_DOCUMENTS = [
    "AI is transforming the tech industry in 2025.",
    "Tesla announces new electric vehicle models for Mars missions.",
    "SpaceX plans to colonize Mars by 2030 with advanced AI systems.",
    "Climate change solutions using AI are gaining traction globally.",
    "The future of AI in healthcare looks promising this year.AI is transforming the tech industry in 2025.",
    "The future of AI in healthcare looks promising this year.",
    "Open-source large language models are democratizing AI innovation worldwide.",
    "AI-driven cybersecurity measures are becoming essential to combat sophisticated threats.",
    "Wearable health devices and genomics are personalizing medicine and enhancing preventive care.",
    "Quantum computing is poised to revolutionize industries requiring vast computational power.",
    "India is projected to become the world's third-largest economy by 2025, driven by strong private consumption and digital transformation.",
    "Global economic growth is slowing due to escalating U.S. tariffs and mounting trade tensions.",
    "China's tightening control over rare earth mineral exports is impacting global technology supply chains.",
    "Sustainable technologies, including green hydrogen and energy-as-a-service models, are gaining momentum.",
    "Digital twins are enhancing predictive analytics and operational efficiency across various sectors.",
    "AI-powered tools are driving rapid advancements in biotechnology, improving diagnostics and treatment options.",
    "Cybersecurity is now considered a critical element of national and global security, with AI playing a pivotal role.",
    "The integration of robotics and automation is significantly boosting operational efficiency in industries.",
    "Climate tech innovations are addressing environmental challenges through AI-driven solutions.",
    "The rise of reasoning AI models is unlocking advanced problem-solving capabilities in autonomous systems.",
    "Globalization is evolving, with a focus on supply chain diversification and resilience amid rising protectionism.",
    "Extended Reality (XR), encompassing VR, AR, and MR, is creating immersive experiences across industries, notably in gaming and entertainment.",
    "The Internet of Things (IoT) is expanding, integrating devices across homes, cities, and industries, leading to increased data generation and the need for robust security measures.",
    "Cybersecurity threats are escalating, with AI-enabled attacks becoming more sophisticated, prompting organizations to invest in advanced security solutions.",
    "The metaverse is emerging as a significant market, blending physical and digital realities to create immersive virtual environments.",
    "5G and the early adoption of 6G technologies are revolutionizing connectivity, enabling innovations in IoT, smart cities, and autonomous systems.",
    "Remote and hybrid work models are becoming the norm, driving demand for collaboration tools and reshaping workplace dynamics.",
    "Green technology and renewable energy sectors are experiencing exponential growth, driven by global sustainability commitments.",
    "Biotechnology and genomics are advancing rapidly, with breakthroughs in gene editing and personalized medicine transforming healthcare.",
    "Neurological enhancements, such as brain-machine interfaces, are being developed to improve cognitive abilities and human-computer interactions.",
    "Polyfunctional robots are replacing traditional task-specific machines, offering versatility and efficiency across various industries.",
    "Circular economy principles are being adopted widely, focusing on product life extension, resource efficiency, and waste reduction.",
    "Water stewardship technologies, including desalination and air-to-water generators, are addressing global water scarcity challenges.",
    "Climate resilience initiatives, like community-led green infrastructure projects, are gaining prominence in urban planning.",
    "The gig and remote work economy is expanding, leading to increased demand for coworking spaces and remote work technologies.",
    "Cryptocurrencies and central bank digital currencies (CBDCs) are transforming financial ecosystems and payment systems.",
    "Environmental, Social, and Governance (ESG) considerations are central to corporate strategies, influencing investment and operational decisions.",
    "AI is playing a crucial role in economic planning, enabling data-driven policy decisions and growth strategies.",
    "Global trade dynamics are shifting, with countries focusing on regional agreements and technology exchange collaborations.",
    "Health economics is becoming a focal point, with increased investments in healthcare R&D and health-tech startups addressing global challenges.",
    "Supply chain resilience is prioritized, with businesses diversifying suppliers and investing in local manufacturing hubs.",
    "Emerging markets in Africa, Asia, and South America are gaining prominence due to young populations and rapid urbanization.",
    "Advanced energy storage solutions, like solid-state batteries, are enhancing the reliability of renewable energy sources.",
    "Carbon capture and utilization (CCU) technologies are gaining momentum, offering pathways to decarbonize industrial sectors.",
    "Synthetic biology is opening new possibilities in bio-based materials, sustainable fuels, and lab-grown meat production.",
    "Microbiome research is unlocking new approaches to treating chronic diseases and improving overall health.",
    "Quantum computing developments are accelerating, with applications in cryptography, optimization, and complex simulations.",
    "Smart grids, utilizing AI, are optimizing energy distribution and consumption, facilitating the integration of renewable energy sources.",
    "Digital-first healthcare models are emerging, leveraging telemedicine and AI-driven diagnostics to enhance patient care.",
    "Energy-as-a-Service models are gaining traction, allowing consumers to subscribe to energy solutions rather than owning infrastructure.",
    "Green hydrogen is emerging as a clean alternative fuel for transportation and power generation, supporting decarbonization efforts.",
    "Techshoring, or the relocation of technology operations to more favorable regions, is influencing global business strategies.",
    "Hyperconnectivity, enabled by advancements in IoT and blockchain, is transforming business operations and supply chain management.",
    "Environmental monitoring tools are becoming integral for businesses to meet net-zero targets and comply with ESG regulations.",
    "AI's environmental impact is under scrutiny, with efforts to balance its benefits against the associated energy consumption and emissions.",
    "Data center electricity demand is projected to increase significantly, prompting investments in renewable and nuclear energy sources.",
    "Companies are increasingly investing in climate adaptation strategies, recognizing the financial opportunities in resilience-focused products and services.",
    "Japan is reforming privacy regulations to facilitate AI integration in healthcare, aiming to address medical burdens and improve diagnostics.",
    "The global economy is transitioning away from traditional 'boom and bust' cycles, influenced by mega forces like AI and demographic trends.",
    "Community-centric sustainability initiatives are fostering climate resilience through projects like community solar and flood management systems.",
    "Waste-to-resource technologies, including anaerobic digestion and gasification, are gaining importance in the circular bioeconomy.",
    "Insect-protein farming is becoming mainstream, turning low-grade food waste into valuable proteins and fats for sustainable consumption.",
    "The 2023\u20132025 global coral bleaching event is impacting approximately 84% of the Earth's coral reef ecosystems, highlighting the urgency of addressing climate change.",
    "The U.S. and China have agreed to a 90-day pause on tariff increases, temporarily easing global trade tensions.",
    "The United Nations has revised its global economic growth forecast downward due to escalating U.S. tariffs and mounting global trade tensions.",
    "Developments in the Ukraine-Russia war remain a significant global focus, with ongoing diplomatic tensions and calls for peaceful resolutions.",
    "Summer 2025 fragrance trends embrace bold, fresh, and playful scents that reflect the joys of the season.",
    "The Global South is gaining attention as a viable diversification opportunity for long-term investors, attracting significant foreign direct investment.",
    "The U.S. healthcare system, despite its inefficiencies, significantly contributes to the nation's GDP and job creation, raising concerns about systemic failures.",
    "5G-Advanced technology is being deployed, offering enhanced connectivity and supporting advanced applications like extended reality and autonomous vehicles.",
    "Healthcare organizations are focusing on digital transformation, integrating AI and machine learning to improve diagnoses and operational efficiency.",
    "Climate change is directly impacting healthcare, with extreme weather events challenging health systems to maintain continuity and assist affected communities.",
    "Generative AI is emerging as a powerful tool in healthcare, promising to boost clinician productivity and streamline administrative tasks.",
    "Minimally invasive surgical procedures are transforming patient care, offering faster recovery and reduced complications.",
    "The integration of AI in cancer treatments is enhancing patient care by detecting signs of cardiotoxicity early in the treatment process.",
    "Healthcare organizations are prioritizing data governance to ensure the effective adoption of AI solutions.",
    "The adoption of AI in healthcare is streamlining administrative tasks and improving patient engagement.",
    "Healthcare finance trends in 2025 focus on making the patient financial experience less fragmented and more responsive.",
    "The healthcare industry is undergoing rapid transformation, creating a more connected, efficient, and patient-centered environment.",
    "Healthcare organizations are focusing on person-centered and technology-enabled transformation to maintain security and resilience.",
    "The breadth of climate change is directly impacting healthcare, with extreme weather events challenging health systems.",
    "Healthcare organizations are investing in cyber resilience to protect against increasing cyberattacks.",
    "The healthcare industry is balancing investments in growth and innovation with essential actions to maintain security and resilience.",
    "Healthcare leaders are prioritizing long-term transformation while responding to emerging risks like cyberattacks and climate disasters.",
    "The healthcare industry is focusing on digital transformation to enhance operational efficiency and patient care.",
    "Healthcare organizations are adopting AI to simplify complex diagnostics and improve patient outcomes.",
    "The integration of AI in healthcare is elevating the skills of healthcare professionals and enhancing patient care.",
    "Healthcare organizations are leveraging AI to detect signs of cardiotoxicity early in cancer treatments.",
    "The adoption of AI in healthcare is enabling less experienced professionals to provide high-quality care with confidence.",
    "Healthcare organizations are focusing on transforming the physical care space to integrate new technologies.",
    "The accelerated adoption of AI is bringing new technologies into the patient room, enhancing patient care.",
    "Healthcare organizations are considering change from a smart hospital approach to integrate new technologies.",
    "The integration of AI in healthcare is streamlining administrative tasks and improving patient engagement.",
    "Healthcare organizations are focusing on data governance to ensure the effective adoption of AI solutions.",
    "The adoption of AI in healthcare is simplifying complex diagnostics and improving patient outcomes.",
    "Healthcare organizations are adopting AI to simplify complex diagnostics and improve patient outcomes.Agentic AI systems are transforming industries by making autonomous decisions.",
    "Post-quantum cryptography is becoming essential for cybersecurity.",
    "Edge computing optimizes real-time data processing in 2025.",
    "Synthetic media created by AI is revolutionizing content production.",
    "Neuromorphic chips mimic the brain to enhance AI performance.",
    "AI governance platforms help businesses manage ethics and compliance.",
    "Federated learning enables collaborative AI training while preserving privacy.",
    "AutoML simplifies AI model building for non-experts.",
    "6G connectivity promises faster and more reliable wireless communication.",
    "AR/VR integration is enhancing user experiences in various sectors.",
    "Blockchain applications are expanding beyond cryptocurrencies.",
    "Biotechnology innovations are leading to breakthroughs in healthcare.",
    "Sustainable tech is focusing on reducing environmental impact.",
    "Quantum computing is solving complex problems beyond classical capabilities.",
    "Cybersecurity advancements are addressing emerging digital threats.",
    "Fast-learning robots are approaching general-purpose utility.",
    "Cleaner jet fuels are being developed from alternative sources.",
    "Long-acting HIV prevention meds could help end AIDS.",
    "AI is elevating the reach and remit of the tech function.",
    "Abundance, abstraction, and autonomy are pillars of future technology.",
    "India launched Operation Sindoor with missile strikes in May 2025.",
    "Pakistan downed Indian jets in response to missile strikes.",
    "Advanced military tech like BrahMos and Rafale used in conflict.",
    "Ceasefire between India and Pakistan is considered a temporary measure.",
    "Kashmiris remain fearful amid uneasy peace post-conflict.",
    "Operation Sindoor involved cross-border actions targeting terrorist threats.",
    "India's military response is described as 'paused' not ended.",
    "Analysts discuss gains and losses from the India-Pakistan standoff.",
    "Explosions reported after India and Pakistan agreed to ceasefire.",
    "India's air defense system intercepted objects post-ceasefire announcement.",
    "WNBA 2025 season opens with Caitlin Clark vs Angel Reese rivalry.",
    "State of Origin rugby teams hit by injuries; debutants named.",
    "Aaron Rodgers joins Steelers, bringing big expectations in NFL.",
    "Jaylin Lane represents the Commanders at NFL Rookie Premiere.",
    "Derek Carr retires due to shoulder injury, raising questions.",
    "Max Verstappen wins F1's Emilia-Romagna Grand Prix, ending Piastri's streak.",
    "Thunder to host Nuggets in Game 7 of Western Conference Semifinals.",
    "Red Sox manager Alex Cora to miss game for daughter's graduation.",
    "Phillies reliever Jose Alvarado suspended 80 games by MLB.",
    "Jayson Tatum's Achilles injury casts shadow over Celtics' future.",
    "Kannada film 'Mithya' explores an 11-year-old's journey with grief.",
    "Nodidavaru Enanthare questions existence through romantic drama.",
    "Telugu film 'Jai Hanuman' features mythological themes.",
    "Nikhil Siddhartha's 'Swayambhu' set to release in September.",
    "Tamil movie 'Veera Dheera Sooran: Part 2' continues action saga.",
    "Santhanam's 'Devil\u2019s Double Next Level' blends horror and comedy.",
    "Upcoming Tamil movie 'Ace' stars Vijay Sethupathi and Rukmini Vasanth.",
    "Tamil film 'Dhruva Natchathiram' featuring Vikram set to release.",
    "Naa Naa, starring Sasikumar and Sarathkumar, releasing on May 15.",
    "Maaman, featuring Soori and Aishwarya Lekshmi, releasing on May 16.",
    "Malayalam film 'Rekhachithram' receives critical acclaim.",
    "Ponman explores complex human emotions and relationships.",
    "Bollywood's 'Bhool Chuk Maaf' starring Rajkummar Rao releases May 23.",
    "Jewel Thief: The Heist Begins stars Saif Ali Khan in action-packed role.",
    "Dilli Dark, a comedy-drama, set to release on May 23.",
    "Kapkapiii, featuring Shreyas Talpade and Tusshar Kapoor, releasing soon.",
    "Kesari Veer, starring Suniel Shetty and Vivek Oberoi, releasing May 23.",
    "Sister Midnight, with Radhika Apte, set for May 23 release.",
    "Tamil film 'Manamey' streaming on Aha Tamil from May 16.",
    "Gangers available on Amazon Prime Video from May 15.",
    "Nesippaya streaming on Sun Nxt and Lionsgate Play from May 16.",
    "C4 Cinta (Malaysian Tamil) available on Netflix from May 12.",
    "India's defense budget sees significant increase post-conflict.",
    "Kashmir's development accelerates following revocation of Article 370.",
    "RPI aims to unite factions to form a powerful political force.",
    "Legislation proposed to prevent diversion of social justice funds.",
    "RPI to participate in local elections as part of Mahayuti alliance.",
    "Representation of RPI workers in governance bodies advocated.",
    "India's military strategy focuses on precision and preparedness.",
    "Pakistan's narrative challenges India's claims post-conflict.",
    "International community monitors India-Pakistan tensions closely.",
    "Humanitarian concerns rise amid displacement in conflict zones.",
    "Technological advancements influence modern warfare tactics.",
    "Media coverage impacts public perception of the conflict.",
    "Diplomatic efforts continue to maintain ceasefire stability.",
    "Cybersecurity measures heightened in response to regional tensions.",
    "Economic implications of the conflict analyzed by experts.",
    "Social media platforms play role in information dissemination.",
    "Public sentiment in India and Pakistan remains polarized.",
    "Cross-border trade affected by recent hostilities.",
    "Cultural exchanges between nations face setbacks post-conflict.",
    "Educational institutions in border areas experience disruptions.",
    "Healthcare services strained due to conflict-related casualties.",
    "Environmental impact of military actions under scrutiny.",
    "Reconstruction efforts begin in affected regions.",
    "Veterans and military families receive increased support.",
    "Peacebuilding initiatives gain momentum among civil societies.",
    "Youth engagement in peace processes encouraged.",
    "Art and literature reflect themes of conflict and reconciliation.",
    "Religious leaders advocate for harmony and understanding.",
    "Community resilience showcased in rebuilding efforts.",
    "International aid organizations provide assistance to displaced populations.",
    "Policy reforms considered to address root causes of conflict.",
    "Historical context of India-Pakistan relations revisited.",
    "Academic research focuses on conflict resolution strategies.",
    "Technology used to document and archive conflict events.",
    "Virtual reality experiences created to promote empathy and awareness.",
    "Documentaries and films produced to depict the human cost of war.",
    "Music and performance arts serve as mediums for healing.",
    "Grassroots movements advocate for lasting peace.",
    "Educational curricula updated to include peace education.",
    "Media literacy programs implemented to combat misinformation.",
    "Interfaith dialogues organized to foster mutual respect.",
    "Sports events used as platforms for unity and collaboration.",
    "Environmental conservation projects initiated in border regions.",
    "Public health campaigns address trauma and mental health.",
    "Economic development plans focus on sustainable growth.",
    "Infrastructure projects aim to connect isolated communities.",
    "Digital inclusion efforts bridge the technology gap.",
    "Entrepreneurship programs support local economies.",
    "Civic engagement initiatives empower citizens.",
    "Legal frameworks strengthened to protect human rights.",
    "Transparency and accountability emphasized in governance.",
    "Cultural heritage preservation prioritized amid reconstruction.",
    "Language and translation services expanded for inclusivity.",
    "Public transportation systems improved for accessibility.",
    "Renewable energy projects launched to ensure energy security.",
    "Water resource management strategies implemented.",
    "Agricultural support provided to restore food security.",
    "Disaster preparedness plans updated for future resilience.",
    "Climate change adaptation measures integrated into policies.",
    "Wildlife conservation efforts intensified in conflict zones.",
    "Urban planning incorporates principles of sustainability.",
    "Public-private partnerships foster innovation and investment.",
    "Community policing models adopted to enhance safety.",
    "Judicial reforms aim to expedite justice delivery.",
    "Anti-corruption measures reinforced to build trust.",
    "Digital governance platforms enhance service delivery.",
    "Data privacy regulations updated to protect citizens.",
    "Artificial intelligence applied to improve public services.",
    "E-governance initiatives streamline administrative processes.",
    "Open data policies promote transparency and research.",
    "Smart city projects leverage technology for urban development.",
    "Telemedicine services expand healthcare access.",
    "Online education platforms bridge learning gaps.",
    "Remote work policies adapted to changing workforce dynamics.",
    "Gig economy regulations ensure worker protections.",
    "Financial inclusion programs reach underserved populations.",
    "Microfinance initiatives support small businesses.",
    "Social entrepreneurship encouraged through incentives.",
    "Tourism strategies revamped to promote cultural exchange.",
    "Creative industries receive support for economic growth.",
    "Intellectual property rights enforcement strengthened.",
    "Digital literacy campaigns target marginalized communities.",
    "Cybersecurity awareness programs educate the public.",
    "Online safety measures protect vulnerable users.",
    "Artificial intelligence ethics frameworks developed.",
    "Robotics integrated into manufacturing and services.",
    "Space exploration missions inspire scientific curiosity.",
    "STEM education initiatives prepare future innovators.",
    "Research and development funding increased.",
    "International collaborations drive scientific breakthroughs.",
    "Open science practices promote knowledge sharing.",
    "Citizen science projects engage the public in research.",
    "Science communication efforts demystify complex topics.",
    "Public libraries evolve into community learning hubs.",
    "Museums and science centers offer interactive exhibits.",
    "Science festivals celebrate discovery and innovation.",
    "Academic institutions prioritize interdisciplinary studies.",
    "Mentorship programs support emerging scientists.",
    "Scholarship opportunities expand access to education.",
    "Online courses and MOOCs democratize learning.",
    "Language learning platforms connect global communities.",
    "Cultural exchange programs foster mutual understanding.",
    "Volunteer opportunities promote civic responsibility.",
    "Youth leadership programs cultivate future changemakers.",
    "Senior citizen engagement initiatives value experience.",
    "Inclusive policies ensure representation of all groups.",
    "Gender equality efforts address systemic barriers.",
    "Disability rights movements advocate for accessibility.",
    "LGBTQ+ rights campaigns promote acceptance and inclusion.",
    "Mental health awareness reduces stigma and supports well-being."
]

@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource
def x_client():
    """Return a tweepy client, or None if credentials are not configured."""
    creds = {
        "bearer_token": os.getenv("X_BEARER_TOKEN"),
        "consumer_key": os.getenv("X_API_KEY"),
        "consumer_secret": os.getenv("X_API_SECRET"),
        "access_token": os.getenv("X_ACCESS_TOKEN"),
        "access_token_secret": os.getenv("X_ACCESS_TOKEN_SECRET"),
    }
    if not all(creds.values()):
        return None
    import tweepy

    return tweepy.Client(**creds)


@st.cache_data(ttl=300)
def fetch_x_posts(query: str, max_results: int = 25) -> list[str]:
    client = x_client()
    if client is None:
        return FALLBACK_DOCUMENTS
    try:
        tweets = client.search_recent_tweets(
            query=query, max_results=max(10, min(max_results, 100)),
            tweet_fields=["text"],
        )
        documents = [t.text for t in tweets.data] if tweets.data else []
        return documents or FALLBACK_DOCUMENTS
    except Exception as exc:  # rate limit / auth / network -> offline corpus
        st.warning(f"X API unavailable ({exc}). Showing fallback corpus results.")
        return FALLBACK_DOCUMENTS


def semantic_search(model, documents: list[str], query: str, top_k: int = 5):
    """Rank documents by cosine similarity to the query via FAISS."""
    if not documents:
        return []
    embeddings = model.encode(
        documents, convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product = cosine
    index.add(embeddings)
    query_vec = model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    k = min(top_k, len(documents))
    scores, indices = index.search(query_vec, k)
    return [
        (documents[i], float(scores[0][rank]))
        for rank, i in enumerate(indices[0])
        if 0 <= i < len(documents)
    ]


def main():
    st.title("AI-Powered Semantic Search with Live X Data")
    st.write("Search real-time X posts by meaning, not just keywords.")
    model = load_model()
    query = st.text_input(
        "Enter your search query:", placeholder="e.g. AI in healthcare"
    )
    top_k = st.slider("Number of results", 1, 10, 5)
    if query:
        documents = fetch_x_posts(query)
        st.caption(f"Searching {len(documents)} documents")
        for text, score in semantic_search(model, documents, query, top_k):
            st.markdown(f"**{text}**")
            st.caption(f"Cosine similarity: {score:.3f}")
            url = "https://x.com/search?q=" + urllib.parse.quote(text)
            st.markdown(f"[Search on X]({url})")
    st.markdown("---")
    st.caption(
        "Built with Streamlit, Sentence-BERT and FAISS. "
        "IEEE ICIDCA 2025 - DOI 10.1109/ICIDCA66325.2025.11280585"
    )


if __name__ == "__main__":
    main()
