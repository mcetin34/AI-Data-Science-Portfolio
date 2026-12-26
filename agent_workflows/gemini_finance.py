"""Sequential historical finance workflow. No orchestration framework required."""
def run_workflow(client, financial_summary, model_name="gemini-3.5-flash-lite"):

    # Shared role-based function
    
    def run_agent(role, task, context):
    
        prompt = f"""
        You are a {role}.
    
        Your task:
        {task}
    
        Use the following information:
        {context}
    
        Use only the provided data.
        Do not invent numerical values.
        """
    
        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )
    
        if not response.text:
            raise RuntimeError("Gemini returned no text.")
        return response.text

    # Financial Analyst Agent
    
    financial_report = run_agent(
    
        role='Financial Data Analyst',
    
        task="""
        Analyze the historical financial performance of the stocks.
        Compare average daily returns and cumulative price returns.
        Identify key performance differences.
        Do not provide investment recommendations.
        """,
    
        context=financial_summary
    )
    

    # Risk Analyst Agent
    
    risk_report = run_agent(
    
        role='Financial Risk Analyst',
    
        task="""
        Analyze historical volatility, minimum and maximum
        daily returns, and stock return correlations.
    
        Evaluate the relationship between historical risk
        and return.
    
        Verify the previous analyst's findings.
        Do not provide investment recommendations.
        """,
    
        context=f"""
        Original Financial Data:
        {financial_summary}
    
        Financial Analyst Report:
        {financial_report}
        """
    )
    

    # Financial Report Analyst Agent
    
    final_report = run_agent(
    
        role='Financial Report Analyst',
    
        task="""
        Review the financial analysis and risk analysis reports.
    
        Prepare a comprehensive historical financial assessment
        including the following sections:
    
        1. Executive Summary
        2. Financial Performance
        3. Risk Assessment
        4. Stock Return Correlations
        5. Key Findings
        6. Limitations
        7. Conclusion
    
        Verify numerical values against the original data.
        Do not invent information.
        Do not provide investment recommendations.
        """,
    
        context=f"""
        Original Financial Data:
        {financial_summary}
    
        Financial Analyst Report:
        {financial_report}
    
        Risk Analyst Report:
        {risk_report}
        """
    )
    return {"financial": financial_report, "risk": risk_report, "final": final_report}
