import os
import sys
from src.chatbot import CodeCompanionBot

def main():
    """
    The main entry point for the chatbot CLI.
    """
    print("Welcome to Code Companion!")
    print("This is a chatbot that can answer your programming questions.")
    print("Type 'exit' or 'quit' to end the session.\n")

    # Construct the path to the data file relative to this script's location
    # This makes the script runnable from any directory
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(current_dir, '..')
        data_file_path = os.path.join(project_root, 'data', 'articles.csv')
        
        # Ensure the .env file is present before initializing the bot
        env_path = os.path.join(project_root, '.env')
        if not os.path.exists(env_path):
            print("Error: '.env' file not found.")
            print("Please rename '.env.example' to '.env' and fill in your Azure credentials.")
            sys.exit(1)
            
        bot = CodeCompanionBot(data_file_path=data_file_path)
    
    except ValueError as e:
        print(f"Initialization Error: {e}")
        print("Please ensure your .env file is correctly configured.")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"Data file not found: {e}")
        sys.exit(1)
    except Exception as e:
        # Catching other potential startup errors (e.g., package not found)
        print(f"An unexpected error occurred during startup: {e}")
        sys.exit(1)
        
    print("\nInitialization complete. You can now ask your questions.")
    print("-" * 50)

    while True:
        try:
            question = input("You: ")
            if question.lower() in ["exit", "quit"]:
                print("Bot: Goodbye!")
                break
            
            if not question.strip():
                continue

            answer = bot.ask(question)
            print(f"Bot: {answer}\n")

        except KeyboardInterrupt:
            print("\nBot: Goodbye!")
            break
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            # Continue the loop so the user can try again
            continue

if __name__ == "__main__":
    main()
