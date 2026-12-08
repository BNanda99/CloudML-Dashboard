# AWS deployment starter

This project includes an AWS SAM template for an API Gateway + Lambda + S3 + DynamoDB baseline.

## Prerequisites
- AWS account and configured AWS CLI credentials
- AWS SAM CLI
- Docker

## Important deployment note
The SAM template is a deployment starter, not a one-click production release. Before deployment:
1. Add `mangum` to the deployment requirements/package (it adapts FastAPI/ASGI to Lambda).
2. Package the application and model artifact for Lambda, or load a versioned model from the private S3 bucket at cold start.
3. Review IAM policies, API authentication (Amazon Cognito or IAM), throttling, logging, encryption and retention.
4. Configure DynamoDB writes if prediction audit records are required.
5. Build and test in the target AWS region.

Example:
```bash
sam build --template-file aws/template.yaml
sam deploy --guided --template-file .aws-sam/build/template.yaml
```

The default region recommendation in this project is `ap-south-1` (Mumbai), but select the region approved for your account and data residency requirements.
