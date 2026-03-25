from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():

    print("Generating summary...")
    
    information = """
    Nokia Corporation[6][a] is a Finnish multinational telecommunications, information technology, and consumer electronics corporation, originally established as a pulp mill in 1865. Nokia's main headquarters are in Espoo, Finland, in the Helsinki metropolitan area,[4] but the company's actual roots are in the Tampere region of Pirkanmaa.[7] In 2020, Nokia employed approximately 92,000 people[8] across over 100 countries, did business in more than 130 countries, and reported annual revenues of around €23 billion.[5] Nokia is a public limited company listed on the Nasdaq Helsinki and New York Stock Exchange.[9] It was the world's 415th-largest company measured by 2016 revenues, according to the Fortune Global 500, having peaked at 85th place in 2009.[10] It is a component of the Euro Stoxx 50 stock market index.[11][12]
    The company has operated in various industries over the past 150 years. It was founded as a pulp mill and had long been associated with rubber and cables, but since the 1990s has focused on large-scale telecommunications infrastructure, technology development, and licensing.[13] Nokia made significant contributions to the mobile telephony industry, assisting in the development of the GSM, 3G, and LTE standards. For a decade beginning in 1998, Nokia was the largest worldwide vendor of mobile phones and smartphones. In the later 2000s, however, Nokia suffered from a series of poor management decisions and soon saw its share of the mobile phone market drop sharply.
    After a partnership with Microsoft and Nokia's subsequent market struggles,[14][15][16] in 2014, Microsoft bought Nokia's mobile phone business,[17][18] incorporating it as Microsoft Mobile.[19] After the sale, Nokia began to focus more on its telecommunications infrastructure business and on Internet of things technologies, marked by the divestiture of its Here mapping division and the acquisition of Alcatel-Lucent, including its Bell Labs research organization.[20] The company also experimented with virtual reality and digital health, the latter through the purchase of Withings.[21][22][23][24] The Nokia brand returned to the mobile and smartphone market in 2016 through a licensing arrangement with HMD.[25] Nokia continues to be a major patent licensor for most large mobile phone vendors.[26] As of 2018, Nokia is the world's third-largest network equipment manufacturer.[27]
    The company was viewed with national pride by Finns, as its mobile phone business made it by far the largest worldwide company and brand from Finland.[28] At its peak in 2000, Nokia accounted for 4% of the country's GDP, 21% of total exports, and 70% of the Nasdaq Helsinki market capital.[29][30]
    """

    summary_template = """
    given the information {information} about the company I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template)
    
    llm = ChatOllama(temperature=0, model="gemma3:270m")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})

    print(response.content)


if __name__ == "__main__":
    main()
