
from retriever import retrieve_context
from generator import generate_answer


def main():

    print("\n================================")
    print("       Welcome to AcneAssist")
    print("================================")

    while True:

        question = input("\nAsk your acne-related question: ")

        if question.lower() in ["exit", "quit", "bye"]:
            print("Thank you for using AcneAssist!")
            break

        # Step 1: Retrieve relevant information
        results = retrieve_context(question, top_k=3)

        # Step 2: Combine retrieved chunks into context
        context = "\n\n".join(
            str(result) for result in results
        )

        # Step 3: Generate answer using LLM
        answer = generate_answer(question, context)

        # Step 4: Display answer
        print("\nAcneAssist:")
        print(answer)


if __name__ == "__main__":
    main()
