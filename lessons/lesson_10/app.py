#!/usr/bin/env python3
"""Local Gradio application for the fictional ExampleMart chatbot."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from course_utils.modeling import load_model,generate


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--adapter',type=Path,default=ROOT/'outputs/project_b/lora_r8/adapter')
    p.add_argument('--host',default='127.0.0.1')
    args=p.parse_args()
    if not args.adapter.exists(): raise SystemExit('No support adapter found; run Lesson 9.')
    import gradio as gr
    tokenizer,model=load_model(adapter=str(args.adapter))
    def respond(message):
        return generate(tokenizer,model,'b',message,max_new_tokens=110)
    interface=gr.Interface(fn=respond,inputs=gr.Textbox(label='Customer question'),
                           outputs=gr.Textbox(label='ExampleMart response'),
                           title='ExampleMart — fictional training demo',
                           description='Synthetic support policies only. No real orders or accounts.')
    interface.launch(server_name=args.host,share=False)

if __name__=='__main__':main()
