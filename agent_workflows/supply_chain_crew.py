"""CrewAI workflow for the sample supply chain summaries."""
async def run_crew(api_key, analysis_summary):
    from crewai import Agent, Task, Crew, Process, LLM
    llm = LLM(model="openai/openrouter/free", base_url="https://openrouter.ai/api/v1", api_key=api_key, temperature=0.3)

    # 1- Data Analyst Agent
    
    data_analyst = Agent(
        role='Supply Chain Data Analyst',
    
        goal='Analyze supply chain data and identify key business insights',
    
        backstory='You are an experienced data analyst specializing in supply chain management.',
    
        llm=llm,
        verbose=False,
        max_iter=5,
        max_retry_limit=1,
        allow_delegation=False
    )

    # 2- Risk Analyst Agent
    
    risk_analyst = Agent(
        role='Supply Chain Risk Analyst',
    
        goal='Analyze supply chain data and identify potential risks',
    
        backstory='You are an experienced risk analyst specializing in supply chain management.',
    
        llm=llm,
        verbose=False,
        max_iter=5,
        max_retry_limit=1,
        allow_delegation=False
    )

    # 3- Business Consultant Agent (İş Danışmanı)
    
    business_consultant = Agent(
        role='Supply Chain Business Consultant',
    
        goal='Analyze supply chain data and provide business recommendations',
    
        backstory='You are an experienced business consultant specializing in supply chain management.',
    
        llm=llm,
        verbose=False,
        max_iter=5,
        max_retry_limit=1,
        allow_delegation=False
    )

    # Data Analysis Task
    
    data_analysis_task = Task(
    
        description=f"""
        Analyze the following supply chain data.
    
        {analysis_summary}
    
        Identify key findings related to sales, inventory,
        suppliers, manufacturing, quality and logistics.
    
        Use only the provided data.
        Do not invent numerical values.
        Treat manufacturing costs and Costs as numeric averages, not percentages or totals. Currency and time units are unspecified. Do not infer stock coverage periods or count defective units from unweighted mean rates. Pending inspection records are not failed inspections. Check exact supplier and transport values against the input. Label any suggested thresholds or timelines as proposals. Do not invent dates, company names or amounts.
        """,
    
        expected_output='A structured report containing key supply chain findings supported by numerical evidence.',
    
        agent=data_analyst
    )

    # Risk Analysis Task
    
    risk_analysis_task = Task(
    
        description=f"""
        Identify potential supply chain risks using the following data:
    
        {analysis_summary}
    
        Evaluate inventory shortages, supplier performance,
        quality problems and logistics risks.
    
        Use only the provided data and previous analysis results.
        Treat manufacturing costs and Costs as numeric averages, not percentages or totals. Currency and time units are unspecified. Do not infer stock coverage periods or count defective units from unweighted mean rates. Pending inspection records are not failed inspections. Check exact supplier and transport values against the input. Label any suggested thresholds or timelines as proposals. Do not invent dates, company names or amounts.
        """,
    
        expected_output='A structured risk report with risk levels, supporting evidence and potential impacts.',
    
        agent=risk_analyst,
    
        context=[data_analysis_task]
    )

    # Business Recommendation Task
    
    business_recommendation_task = Task(
    
        description=f"""
        Review the data analysis and risk analysis reports.
        Cross-check their claims against this evidence:
        {analysis_summary}
    
        Develop practical business recommendations to improve
        inventory management, supplier performance, production
        quality and logistics efficiency.
    
        Prioritize recommendations according to business impact.
        Do not invent numerical values.
        Treat manufacturing costs and Costs as numeric averages, not percentages or totals. Currency and time units are unspecified. Do not infer stock coverage periods or count defective units from unweighted mean rates. Pending inspection records are not failed inspections. Check exact supplier and transport values against the input. Label any suggested thresholds or timelines as proposals. Do not invent dates, company names or amounts.
        Limit the report to 600 words and finish with three prioritized actions.
        """,
    
        expected_output='A comprehensive business report including an executive summary, key findings, risks and prioritized action recommendations.',
    
        agent=business_consultant,
    
        context=[data_analysis_task, risk_analysis_task]
    )

    supply_chain_crew = Crew(
    
        agents=[
            data_analyst,
            risk_analyst,
            business_consultant
        ],
    
        tasks=[
            data_analysis_task,
            risk_analysis_task,
            business_recommendation_task
        ],
    
        process=Process.sequential,
    
        verbose=False
    )
    result = await supply_chain_crew.kickoff_async()
    return result.raw
