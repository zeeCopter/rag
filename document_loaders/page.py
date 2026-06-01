from langchain_community.document_loaders import WebBaseLoader

url = "https://jenni.ai/artificial-intelligence/machine-learning?utm_source=google&utm_medium=cpc&utm_campaign=23552383580&utm_term=&utm_content=&cmc_adid=ga__23552383580&utm_group=&tw_source=google&tw_adid=&tw_campaign=23552383580&tw_kwdid=&gad_source=1&gad_campaignid=23547217407&gbraid=0AAAAAou4ae0Z8K3f59hQgYhBnUZl3Qcv1&gclid=CjwKCAjw8uTQBhAdEiwAVvtJynePOtUO4_JN5R_xiwM6JuUrIhXJjJCh2l40hMdwFOhKTeWUD2O46BoCpnMQAvD_BwE"

loader = WebBaseLoader(url)
docs = loader.load()

print(docs[0].page_content)