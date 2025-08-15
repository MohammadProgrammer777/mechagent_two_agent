from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
import os
from crewai_tools import CodeInterpreterTool

# A 1 m-by-1 m elastic plate has Young’s modulus of 1 GPa and Poisson ratio of 0.3. It has zero displacement on the left edge and 0.1 m displacement along x direction on the right edge. Solve for the displace ment using FENICS.

code_interpreter_tool = CodeInterpreterTool()

def log_all_interactions(step):
    """Custom callback to log all agent interactions"""
    with open("delegation_log.txt", "a") as f:
        f.write(f"{step.raw}\n")

@CrewBase
class TwoAgentMain():
    """TwoAgentMain crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    @agent
    def manager_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['manager_agent'],
            verbose=True,
            allow_delegation=True,
            # allow_code_execution=True,
            # code_execution_mode='safe',
            # reasoning=True,
            max_iter=2,
            tools=[code_interpreter_tool],
        )

    @agent
    def assistant_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['assistant_agent'],
            verbose=True,
            allow_delegation=False,
            # allow_code_execution=True,
            #code_execution_mode='safe',
            # reasoning=True,
            max_iter=2,
        )

    @task
    def problem_solving_task(self) -> Task:
        return Task(
            config=self.tasks_config['problem_solving_task'],
            # callback=lambda output: log_message(self.manager_agent(), output.raw)
        )

    @task
    def code_development_task(self) -> Task:
        return Task(
            config=self.tasks_config['code_development_task'],
            # callback=lambda output: log_message(self.assistant_agent(), output.raw)
        )

    @crew
    def crew(self) -> Crew:
        """Creates the TwoAgentMain crew"""

        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            output_log_file='my_crew_log.json',
        )
