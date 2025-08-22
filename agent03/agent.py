from google.adk.agents import LlmAgent, SequentialAgent

# --- Constants & State Keys ------
GEMINI_MODEL = "gemini-2.5-flash"
STATE_INITIAL_TOPIC = "initial_topic"
STATE_CURRENT_DOC = "current_document"
STATE_CRITICISM = "criticism"

# --- Agent Definitions ---
# STEP 1: Initial Writer Agent (Runs ONCE at the beginning)
initial_writer_agent = LlmAgent(
    name="InitialWriterAgent",
    model=GEMINI_MODEL,
    include_contents='default',
    # MODIFIED Instruction: Ask for a slightly more developed start
    instruction=f""" 
    You are a Creative Writing Assistant tasked with starting a story.
    Write the first draft of a short story (aim for 3-4 sentences).
    Base the content only on the topic provided below. Try to introduce a specific element (like a character, a setting detail, or a starting action) to make it engaging.
    Topic: {{initial_topic}}

    Output only the story/document text. Do not add introductions or explanations.
    """,
    description="Writes the initial document draft based on the topic, aiming for some initial substance.",
    output_key=STATE_CURRENT_DOC,
)

# STEP 2a: Critic Agent (Inside the Refinement Loop)
critic_agent = LlmAgent(
    name="CriticAgent",
    model=GEMINI_MODEL,
    include_contents='none',
    # MODIFIED Instruction: More nuanced completion criteria, look for clear improvement paths.
    instruction=f"""You are a Constructive Critic AI reviewing a short document draft (typically 2-6 sentences). Your goal is balanced feedback.

    **Document to Review:**
    ```
    {{current_document}}
    ```

    **Task:**
    Review the document for clarity, engagement, and coherence according to the initial topic (if known) and give a detail critiques so it can be ready for short movie production.

    Identify 1-2 clear and actionable ways the document could be improved to better capture the topic or enhance reader engagement (e.g., "Needs a stronger opening sentence", "Clarify the character's goal"):
    Provide these specific suggestions concisely. Output *only* the critique text.

    Do not add explanations. Output only the critique.

    """,
    description="Reviews the current draft, providing critique if clear improvements are needed, otherwise signals completion.",
    output_key=STATE_CRITICISM
)


# STEP 2b: Refiner/Exiter Agent (Inside the Refinement Loop)
refiner_agent = LlmAgent(
    name="RefinerAgent",
    model=GEMINI_MODEL,
    # Relies solely on state via placeholders
    include_contents='none',
    instruction=f"""You are a Creative Writing Assistant refining a document based on feedback OR exiting the process.
    **Current Document:**
    ```
    {{current_document}}
    ```
    **Critique/Suggestions:**
    {{criticism}}

    **Task:**
    Analyze the 'Critique/Suggestions'.
    Carefully apply the suggestions to improve the 'Current Document'. Output *only* the refined document text.

    Do not add explanations. Either output the refined document.

    """,
    description="Refines the document based on critique, or calls exit_loop if critique indicates completion.",
    output_key=STATE_CURRENT_DOC # Overwrites state['current_document'] with the refined version
)


topic_requester_agent = LlmAgent(
    name="TopicRequesterAgent",
    model=GEMINI_MODEL,
    # This instruction is what you, the user, will see.
    instruction=f"""  
    You are a Creative Writing Assistant that receive the topics that given by the users. 
    Capture the topics and output the topics ONLY.
    """,
    # The user's response will be saved to the 'initial_topic' state key.
    output_key=STATE_INITIAL_TOPIC,
)

# STEP 3: Overall Sequential Pipeline
creation_agent = SequentialAgent(
    name="IterativeWritingPipeline",
    sub_agents=[
        topic_requester_agent,
        initial_writer_agent, # Run first to create initial doc
        critic_agent,
        refiner_agent
    ],
    description="Writes an initial document and then iteratively refines it with critique using an exit tool."
)

# For ADK tools compatibility, the root agent must be named `root_agent`

root_agent = creation_agent

